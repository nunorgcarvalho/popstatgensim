"""The truth beside relatedness evidence: true pair types and the true pedigree (truth sidecar).

``relatives.truth`` (a truth writer: its files go to the sidecar, never to the release-like
tree) writes, for an output path ``<p>``:

``<p>.pairs.tsv``
    One row per pair of exported samples that is related in the pedigree window or shares an
    IBD segment of at least ``min_cm``: ``ID1 ID2 type label u v a degree mrca_generation
    kinship_pedigree kinship_realized ibd1 ibd2``. ``type`` is ``u{u}v{v}a{a}`` from ``ID1``'s
    view (``u`` meioses up from ``ID1`` to the most recent common ancestors, ``v`` down to
    ``ID2``, ``a`` of them), ``DFC`` for double first cousins, ``CX`` for other complex
    relationships, ``UN`` when no common ancestor lies in the window (background sharing);
    ``label`` is a short name (``PO``, ``FS``, ``HS``, ``GP``, ``AV``, ``1C``, ...;
    `cohort.relatedness.TYPE_LABELS`). ``kinship_pedigree`` is relative to the window's base;
    ``kinship_realized``, ``ibd1`` and ``ibd2`` are the exact realized values since the founders
    (no length threshold).
``<p>.pedigree.tsv``
    The exported samples and their ancestors in the window: ``id father mother sex
    birth_year generation sampled global_index``. Sampled people carry their IID; others are
    ``~<global_index>`` (``~`` never begins a real id); parents outside the window are ``0``;
    ``sex`` is ``male``/``female``; ``birth_year`` is the decimal year (``NA`` when the
    population has no birth years).

The **window** goes ``max_depth`` generations above the earliest exported generation; people in
earlier generations are treated as unrelated founders, so ``max_depth`` bounds the relationships
typed (``max_depth=4`` reaches common ancestors of third cousins of the earliest generation).
Pairs are ordered as in KING (``order="sample"``) or with ``ID1 <= ID2`` as strings
(``order="string"``); ``type`` always reads from ``ID1``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..cohort import relatedness as R
from . import evidence as E
from .tables import pair_columns, write_delimited
from .writers import writer

__all__ = ["write_truth", "window_base"]


def window_base(ctx, max_depth: int) -> int | None:
    """The base generation of the truth window (None when it reaches the founders)."""
    gen = np.asarray(ctx.cohort.pop.individuals.generation)[ctx.samples.idx]
    base = int(gen.min()) - int(max_depth) - 1 if gen.size else -1
    return None if base < 0 else base


@writer("relatives.truth", kind="pairs", truth=True)
def write_truth(ctx, path, *, chrom=None, sex_coding=None, max_depth: int = 4,
                min_cm: float = 1.0, order: str = "sample") -> list[Path]:
    """True pair types and the true pedigree of the exported samples (see the module notes)."""
    pop = ctx.cohort.pop
    ped = pop.pedigree
    base = window_base(ctx, max_depth)
    idx = ctx.samples.idx
    rel = R.related_pairs(ped, idx, base)
    shared = E.segments(ctx, min_cm)
    n_all = pop.individuals.n
    keys = np.unique(np.concatenate([
        np.minimum(rel[:, 0], rel[:, 1]) * n_all + np.maximum(rel[:, 0], rel[:, 1]),
        np.minimum(shared.i, shared.j) * n_all + np.maximum(shared.i, shared.j)]))
    i, j, _ = E.canonical(ctx, keys // n_all, keys % n_all, order)
    tp = R.pair_types(ped, i, j, base_generation=base)
    real = pop.genome.ibd_sharing(i, j) if i.size else None
    cols = pair_columns(ctx, i, j, {
        "type": tp["code"], "label": tp["label"], "u": tp["u"], "v": tp["v"], "a": tp["a"],
        "degree": tp["degree"], "mrca_generation": tp["mrca_generation"],
        "kinship_pedigree": tp["kinship"],
        "kinship_realized": real.kinship if real is not None else np.zeros(0),
        "ibd1": real.ibd1 if real is not None else np.zeros(0),
        "ibd2": real.ibd2 if real is not None else np.zeros(0)},
        order=order, fid=False, names=("ID1", "ID2"))
    path = Path(path)
    out = [write_delimited(path.with_name(path.name + ".pairs.tsv"), cols,
                           float_format=".6g")]
    out.append(_pedigree(ctx, path.with_name(path.name + ".pedigree.tsv"), base))
    return out


def _pedigree(ctx, path: Path, base: int | None) -> Path:
    ind = ctx.cohort.pop.individuals
    gen = np.asarray(ind.generation)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    lo = -1 if base is None else base
    keep = np.zeros(ind.n, dtype=bool)
    front = np.asarray(ctx.samples.idx)
    keep[front] = True
    while front.size:
        par = np.concatenate([mo[front], fa[front]])
        par = par[(par >= 0)]
        par = par[(gen[par] > lo) & ~keep[par]]
        par = np.unique(par)
        keep[par] = True
        front = par
    rows = np.flatnonzero(keep)
    name = np.array([f"~{g}" for g in rows.tolist()], dtype=object)
    sampled = ctx.exported(rows)
    name[sampled] = ctx.samples.iid[ctx.positions(rows[sampled])]
    lookup = dict(zip(rows.tolist(), name.tolist()))
    father = np.array([lookup.get(int(x), "0") for x in fa[rows].tolist()], dtype=object)
    mother = np.array([lookup.get(int(x), "0") for x in mo[rows].tolist()], dtype=object)
    sex = np.where(np.asarray(ind.sex)[rows] == 1, "male", "female").astype(object)
    attrs = ind.attrs
    by = np.asarray(attrs["birth_year"])[rows] if "birth_year" in attrs else \
        np.full(rows.size, np.nan)
    as_str = lambda a: a.astype(str) if a.size else np.zeros(0, dtype=str)  # noqa: E731
    return write_delimited(path, {
        "id": as_str(name), "father": as_str(father), "mother": as_str(mother),
        "sex": as_str(sex), "birth_year": by, "generation": gen[rows].astype(np.int64),
        "sampled": sampled, "global_index": rows}, float_format=".4f")
