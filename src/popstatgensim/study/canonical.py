"""Canonical JSON and digests of specs (integration design section 2.4).

A spec's identity in simmgr is the hash of its canonical JSON, and a population's seed is derived
from the digest of its spec, so the exact form matters and is fixed here: keys sorted, no
whitespace, ASCII only, integers as integers, floats by the shortest representation that round
trips (Python's ``repr``), and NaN or infinity forbidden.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

__all__ = ["canonical_json", "digest"]


def canonical_json(obj: Any) -> str:
    """The canonical JSON text of plain data (dict, list, str, int, float, bool, None)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def digest(obj: Any) -> str:
    """Hexadecimal sha256 of ``canonical_json(obj)``."""
    return hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()
