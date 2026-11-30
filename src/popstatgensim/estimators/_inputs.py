"""Shared input handling of the estimators: GRM lists, labels and names."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..cohort.records import GRM

__all__ = ["RESERVED_LABELS", "check_name", "grm_inputs", "is_grmset"]

#: Component labels that would collide with the error term or Falconer's derived names.
RESERVED_LABELS = {"e", "g", "liab"}


def is_grmset(x: Any) -> bool:
    return hasattr(x, "G") and hasattr(x, "wt") and hasattr(x, "lincomb")


def check_name(kind: str, s: str) -> str:
    if not isinstance(s, str) or not s or "." in s or any(c.isspace() for c in s):
        raise ValueError(f"{kind} {s!r} must be a non-empty str without '.' or whitespace")
    return s


def grm_inputs(grms: Any, names: Sequence[str] | None) -> tuple[Any, list[str], np.ndarray | None]:
    """-> (list of (n, n) arrays, or a Falconer GRMSet; labels; individuals or None)."""
    if is_grmset(grms):
        mats, labels, individuals = grms, [f"grm{k + 1}" for k in range(grms.K)], None
    else:
        items = [grms] if isinstance(grms, (GRM, np.ndarray)) else list(grms)
        if not items:
            raise ValueError("no GRMs given")
        mats, labels, inds = [], [], []
        for k, g in enumerate(items):
            if isinstance(g, GRM):
                mats.append(g.K)
                labels.append(g.label)
                inds.append(g.individuals)
            else:
                a = np.asarray(g)
                if a.ndim != 2 or a.shape[0] != a.shape[1]:
                    raise ValueError(f"GRM {k} must be a GRM record or a square matrix, got shape {a.shape}")
                mats.append(a)
                labels.append(f"grm{k + 1}")
        for k, ind in enumerate(inds[1:], 1):
            if not np.array_equal(ind, inds[0]):
                raise ValueError(f"the GRMs are not over the same individuals in the same order "
                                 f"({labels[0]!r} and {labels[k]!r} differ)")
        individuals = inds[0] if inds else None
    if names is not None:
        names = [names] if isinstance(names, str) else list(names)
        if len(names) != len(labels):
            raise ValueError(f"names has {len(names)} entries for {len(labels)} GRMs")
        labels = names
    for s in labels:
        check_name("GRM label", s)
        if s in RESERVED_LABELS:
            raise ValueError(f"GRM label {s!r} is reserved ({sorted(RESERVED_LABELS)}); pass names=")
    if len(set(labels)) != len(labels):
        raise ValueError(f"GRM labels must be distinct, got {labels}; pass names=")
    return mats, labels, individuals
