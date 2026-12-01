"""The sync lock: what the ``.tex`` looked like when the translation was last accepted.

Integration design section 5.3 ("Following a document that changes"). ``check sync`` compares a
translation with the document as it is; two things need a memory of the document as it was, and
that memory is a committed file, ``verification/sync.lock``, written only by the deliberate
command ``check sync --accept``:

* for every anchor of the translation, a **digest** of its normalized source, and
* the **order** of the anchors in the document.

The file is JSON, sorted and indented, so a diff of two locks reads line by line and the same
document and translation always produce the same bytes::

    {
      "anchors": {
        "box:Additive": {"digest": "3f2a...", "roles": ["assumption"]},
        "label:eq:centered": {"digest": "9c01...", "roles": ["definition"]}
      },
      "format": "psgs.sync_lock/1",
      "order": ["section:sec:base", "box:Additive", "label:eq:y", ...]
    }

Normalization of a digest: the source text an anchor stands for (a box: its statement, the body
before ``\\justification`` and ``\\related``; a display: its source; a quote: the quoted span; a
section: its title), with comments and the notes ``\\toagent``, ``\\toself``, ``\\todo`` and
``\\question`` already blanked and ``\\label`` removed, is passed through :func:`.texdoc.squash`
(all whitespace, spacing commands, alignment marks and sizing commands removed), encoded as UTF-8
and hashed with SHA-256; the first 16 hexadecimal digits are kept. A reflow, a re-indentation or
a ``\\,`` therefore changes nothing; any other edit does.

This module holds the pure parts (the digest, the lock, its text, the comparison). Finding the
anchors of a translation is :func:`.compile.lock_anchors`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .texdoc import squash

__all__ = ["LOCK_FORMAT", "LOCK_FILE", "LockError", "LockedAnchor", "anchor_key", "digest_of",
           "build_lock", "dump_lock", "load_lock", "moved_items", "ordered_keys"]

LOCK_FORMAT = "psgs.sync_lock/1"
LOCK_FILE = "sync.lock"


class LockError(ValueError):
    """The lock file cannot be read."""


@dataclass(frozen=True)
class LockedAnchor:
    """An anchor as found in the document now: its key, position, digest and what uses it."""
    key: str
    kind: str
    pos: int
    digest: str
    roles: tuple[str, ...]      # assumption | claim | definition | end | scope_as_of


def anchor_key(kind: str, value: str, near: str | None = None) -> str:
    """A readable, unique name for an anchor. A long quote is cut and given a short hash."""
    if kind == "quote":
        v = " ".join(value.split())
        h = hashlib.sha256(v.encode("utf-8")).hexdigest()[:8]
        short = v if len(v) <= 40 else v[:37] + "..."
        key = f"quote:{short}#{h}"
    else:
        key = f"{kind}:{value}"
    return f"{key} near:{near}" if near else key


def digest_of(text: str) -> str:
    """The digest of a source text (see the module docstring for the normalization)."""
    return hashlib.sha256(squash(text).encode("utf-8")).hexdigest()[:16]


def ordered_keys(anchors: Mapping[str, LockedAnchor]) -> list[str]:
    """The anchors' keys in the order of the document (ties broken by key, so it is stable)."""
    return [k for k, _ in sorted(anchors.items(), key=lambda kv: (kv[1].pos, kv[0]))]


def build_lock(anchors: Mapping[str, LockedAnchor]) -> dict[str, Any]:
    return {
        "format": LOCK_FORMAT,
        "anchors": {k: {"digest": a.digest, "roles": sorted(a.roles)} for k, a in sorted(anchors.items())},
        "order": ordered_keys(anchors),
    }


def dump_lock(lock: Mapping[str, Any]) -> str:
    """The lock as text: sorted keys, two-space indent, one trailing newline. Deterministic."""
    return json.dumps(lock, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def load_lock(text: str) -> dict[str, Any]:
    try:
        lock = json.loads(text)
    except json.JSONDecodeError as e:
        raise LockError(f"sync.lock is not valid JSON: {e}") from None
    if not isinstance(lock, dict) or lock.get("format") != LOCK_FORMAT:
        raise LockError(f"sync.lock is not a {LOCK_FORMAT} file")
    if not isinstance(lock.get("anchors"), dict) or not isinstance(lock.get("order"), list):
        raise LockError("sync.lock needs `anchors` (a mapping) and `order` (a list)")
    return lock


def _lis(seq: Sequence[int]) -> set[int]:
    """Indices of one longest strictly increasing subsequence of ``seq``."""
    import bisect

    tails: list[int] = []        # indices
    prev = [-1] * len(seq)
    for i, v in enumerate(seq):
        j = bisect.bisect_left([seq[t] for t in tails], v)
        if j > 0:
            prev[i] = tails[j - 1]
        if j == len(tails):
            tails.append(i)
        else:
            tails[j] = i
    out: set[int] = set()
    k = tails[-1] if tails else -1
    while k >= 0:
        out.add(k)
        k = prev[k]
    return out


def moved_items(old_order: Sequence[str], new_order: Sequence[str]) -> list[tuple[str, str | None, str | None, str | None, str | None]]:
    """The anchors present in both orders whose relative order changed, with a smallest set
    reported: those not on a longest common subsequence. Each is ``(key, old_prev, old_next,
    new_prev, new_next)``, the neighbors among the common anchors (``None`` at an end)."""
    common = set(old_order) & set(new_order)
    old = [k for k in old_order if k in common]
    new = [k for k in new_order if k in common]
    if old == new:
        return []
    rank = {k: i for i, k in enumerate(old)}
    keep = _lis([rank[k] for k in new])
    moved = {new[i] for i in range(len(new)) if i not in keep}

    def around(order: list[str], k: str) -> tuple[str | None, str | None]:
        i = order.index(k)
        return (order[i - 1] if i else None, order[i + 1] if i + 1 < len(order) else None)

    return [(k, *around(old, k), *around(new, k)) for k in new if k in moved]
