"""Exact JSON round-trip of the plain Python values a population keeps (internal).

`encode` turns a value into JSON-safe types and `decode` restores it. Plain dicts with string
keys, lists, str, int, float (NaN and infinities included, as Python's json writes them), bool
and None pass through unchanged; everything else is tagged with a one-key dict:

========================== ===============================================================
value                      encoded as
========================== ===============================================================
dict with a non-str key    ``{"__items__": [[key, value], ...]}`` (also used when a str key
                           looks like a tag, ``"__...__"``)
tuple                      ``{"__tuple__": [...]}``
set / frozenset            ``{"__set__": [...]}`` (sorted when possible)
numpy array                ``{"__ndarray__": [...], "dtype": "<f8", "shape": [...]}``
numpy scalar               the Python scalar (int, float, bool)
anything else              ``{"__repr__": "..."}`` with a warning (not restorable)
========================== ===============================================================
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np

__all__ = ["encode", "decode", "dumps", "loads"]

_TAGS = ("__items__", "__tuple__", "__set__", "__ndarray__", "__repr__")


def _tag_like(k: str) -> bool:
    return len(k) > 4 and k.startswith("__") and k.endswith("__")


def encode(x: Any, where: str = "value") -> Any:
    """JSON-safe form of ``x`` (see the module notes)."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, np.generic):
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
    if isinstance(x, dict):
        if all(isinstance(k, str) and not _tag_like(k) for k in x):
            return {k: encode(v, f"{where}.{k}") for k, v in x.items()}
        return {"__items__": [[encode(k, where), encode(v, f"{where}[{k!r}]")] for k, v in x.items()]}
    if isinstance(x, list):
        return [encode(v, f"{where}[{i}]") for i, v in enumerate(x)]
    if isinstance(x, tuple):
        return {"__tuple__": [encode(v, f"{where}[{i}]") for i, v in enumerate(x)]}
    if isinstance(x, (set, frozenset)):
        items = list(x)
        try:
            items = sorted(items)
        except TypeError:
            pass
        return {"__set__": [encode(v, where) for v in items]}
    if isinstance(x, np.ndarray) and x.dtype.kind in "biufU":
        return {"__ndarray__": x.tolist(), "dtype": x.dtype.str, "shape": list(x.shape)}
    warnings.warn(f"{where}: a {type(x).__name__} cannot be written as JSON; its repr is stored "
                  "instead and will not be restored", stacklevel=2)
    return {"__repr__": repr(x)}


def decode(x: Any) -> Any:
    """Inverse of `encode`."""
    if isinstance(x, list):
        return [decode(v) for v in x]
    if not isinstance(x, dict):
        return x
    if len(x) >= 1:
        if "__items__" in x and len(x) == 1:
            return {_hashable(decode(k)): decode(v) for k, v in x["__items__"]}
        if "__tuple__" in x and len(x) == 1:
            return tuple(decode(v) for v in x["__tuple__"])
        if "__set__" in x and len(x) == 1:
            return {_hashable(decode(v)) for v in x["__set__"]}
        if "__ndarray__" in x and set(x) == {"__ndarray__", "dtype", "shape"}:
            return np.array(x["__ndarray__"], dtype=np.dtype(x["dtype"])).reshape(x["shape"])
        if "__repr__" in x and len(x) == 1:
            return x
    return {k: decode(v) for k, v in x.items()}


def _hashable(k: Any) -> Any:
    return tuple(_hashable(v) for v in k) if isinstance(k, list) else k


def dumps(x: Any, where: str = "value", **kw) -> str:
    """``json.dumps(encode(x))``."""
    return json.dumps(encode(x, where), **kw)


def loads(s: str) -> Any:
    """``decode(json.loads(s))``."""
    return decode(json.loads(s))
