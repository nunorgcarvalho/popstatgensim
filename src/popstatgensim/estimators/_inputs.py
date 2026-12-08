"""Shared input handling of the estimators: GRM lists, labels and names."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..cohort.records import GRM

__all__ = ["check_name", "falconer_grms", "grm_inputs", "is_grmset"]


def is_grmset(x: Any) -> bool:
    return hasattr(x, "G") and hasattr(x, "wt") and hasattr(x, "lincomb")


def check_name(kind: str, s: str) -> str:
    """A GRM label or trait name: any non-empty str (labels are kept apart from the quantity
    in every estimate, so no character is reserved)."""
    if not isinstance(s, str) or not s:
        raise ValueError(f"{kind} {s!r} must be a non-empty str")
    return s


def grm_inputs(grms: Any, names: Sequence[str] | None) -> tuple[Any, list[str], np.ndarray | None]:
    """-> (list of matrices, or a Falconer GRMSet; labels; individuals or None).

    A matrix is an (n, n) array, or for a packed `GRM` record its packed float32 triangle (no
    copy), which Falconer takes as it is; `falconer_grms` turns a list holding one into a
    ``GRMSet``."""
    if is_grmset(grms):
        mats, labels, individuals = grms, [f"grm{k + 1}" for k in range(grms.K)], None
    else:
        items = [grms] if isinstance(grms, (GRM, np.ndarray)) else list(grms)
        if not items:
            raise ValueError("no GRMs given")
        mats, labels, inds = [], [], []
        for k, g in enumerate(items):
            if isinstance(g, GRM):
                mats.append(g.K if g.packed is None else g.packed)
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
    if len(set(labels)) != len(labels):
        raise ValueError(f"GRM labels must be distinct, got {labels}; pass names=")
    return mats, labels, individuals


def falconer_grms(mats: Any, labels: Sequence[str], n_threads: int | None) -> Any:
    """What to hand Falconer for the matrices of `grm_inputs`: the list as it is when it holds
    dense arrays only (Falconer converts it), else a ``GRMSet`` built the way Falconer would
    build it from the list (``from_arrays`` on ``n_threads`` threads), which takes packed
    triangles without a copy. The entries Falconer fits are the same either way."""
    if is_grmset(mats) or not any(np.ndim(K) == 1 for K in mats):
        return mats
    from ..core.threads import resolve_threads
    from ._falconer import falconer

    return falconer("greml").GRMSet.from_arrays(list(mats), names=list(labels),
                                                n_threads=resolve_threads(n_threads) or 1)
