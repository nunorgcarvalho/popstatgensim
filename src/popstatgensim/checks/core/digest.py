"""Digests of the compiled plan and of its items (reader design, section 8.3).

``plan_digest`` identifies a whole compiled plan. ``item_digest`` identifies one item (an
assumption, a claim or a definition) by its compiled content only, so that an edit elsewhere in the
document, which moves every offset after it, does not change the digest of a statement it did not
touch. The judge writes both into ``provenance`` of every record it produces; the reader bundle
carries the item's digest, and a record whose ``provenance.item_digest`` differs from the item's is
stale. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

# Keys that hold an offset into the ``.tex`` and nothing else. They sit at the top of an item
# (``position``, ``start``, ``scope_as_of``), in its anchor (``pos``) and in the anchors of its
# scope (``ends``, ``partial_ends``, ``conditional_ends``).
POSITION_KEYS = frozenset({"position", "pos", "start", "scope_as_of"})
# Fields whose content is an expression tree or a free-form check block: no offsets live inside,
# and a key named ``start`` there would be content.
OPAQUE_KEYS = frozenset({"lhs", "rhs", "checks", "options", "tolerance", "for", "expect", "statement",
                         "quote", "structural"})


def canonical(obj: Any) -> str:
    """The canonical JSON text of a value (sorted keys, no spaces): the identity of a record."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_digest(plan: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a compiled plan (a dict)."""
    return sha256(canonical(plan))


def _strip(x: Any, top: bool = False) -> Any:
    if isinstance(x, Mapping):
        out = {}
        for k, v in x.items():
            if k in POSITION_KEYS:
                continue
            out[k] = v if (top and k in OPAQUE_KEYS) else _strip(v)
        return out
    if isinstance(x, (list, tuple)):
        return [_strip(v) for v in x]
    return x


def _without_titles(item: Mapping[str, Any]) -> Mapping[str, Any]:
    """The item without the ``title`` of its sensitivity block(s): a name for people to read, which
    changes nothing a record measured, so renaming a sweep does not make its records stale."""
    checks = item.get("checks")
    blocks = checks.get("sensitivity") if isinstance(checks, Mapping) else None
    if blocks is None:
        return item
    plain = [{k: v for k, v in b.items() if k != "title"} if isinstance(b, Mapping) else b
             for b in (blocks if isinstance(blocks, list) else [blocks])]
    return {**item, "checks": {**checks, "sensitivity": plain if isinstance(blocks, list) else plain[0]}}


def item_digest(item: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a compiled plan item without its positions (and without a
    sweep's ``title``)."""
    return sha256(canonical(_strip(_without_titles(item), top=True)))
