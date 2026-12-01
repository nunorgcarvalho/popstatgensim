"""Index sets: the units a statistic ranges over (integration design, section 3.3).

=====================  ===========================================================================
option                 meaning
=====================  ===========================================================================
(none)                 the individuals of the cohort
``pairs=<relations>``  pairs of individuals: relation names, relation sets
                       (`population.relations.RELATION_SETS`) and ``path(...)`` signatures joined
                       by ``+``; one value per relation when a set or several are named
``pool=true``          with a relation set (or several relations): the pairs of all of them form
                       one index set, a pair present in two relations counted once, and the
                       statistic is computed once (``Units.counts`` and the record's
                       ``provenance["pairs_by_relation"]`` give the pairs per relation)
``members=``           which pairs count: ``both`` members in the cohort, ``anchored``
                       (``j`` in the cohort; for a symmetric relation at least one member, placed
                       as ``j``), or ``parents`` (the two members are the parents of a cohort
                       member: for ``mates``, the matings that produced the cohort). The default
                       is ``anchored`` for a relation whose members are in different generations
                       (``parent_offspring``, ``avuncular``, ...: a pair belongs to the generation
                       of its younger member, the other member wherever it is) and ``both`` for
                       the others
``symmetrize=``        for a symmetric relation, use both orders of every pair (double entry,
                       the default) or the pairs as listed (``false``)
``by=<expr>``          one value per distinct value of the expression (``by=round``,
                       ``by=generation[j]``, ``by=sex``)
``where=<expr>``       keep the units for which the expression is nonzero
``n_pairs``, ``depth``, ``seed_key``  of the sampled relations ``unrelated`` and ``random``
=====================  ===========================================================================

``over=sites``, ``by=site`` and ``sites=`` (site-level index sets) are served by `quantities.site`.

Groups for the jackknife: a pair belongs to the family its ``j`` member was born to (the couple
that are its parents; itself when unknown), so the pairs of one sibship, or of a parent with
several children, are deleted together. With double entry both orders of a pair are one unit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..population.relations import (RELATION_SETS, enumerate_relation, get_relation,
                                    spans_generations)
from ..theory.relatives import PathSignature, signature_name
from .grammar import parse_pairs

__all__ = ["Units", "individual_units", "pair_units", "MEMBERS"]

MEMBERS = ("both", "anchored", "parents")


@dataclass
class Units:
    """The units of one index set: individuals (``ids``) or pairs (``a``, ``b``)."""

    kind: str                              # "individual" or "pair"
    ids: np.ndarray | None = None
    a: np.ndarray | None = None
    b: np.ndarray | None = None
    relation: str | None = None            # registry name (None for a path signature)
    label: str | None = None               # label in a relation index
    symmetric: bool = False
    sampled: bool = False
    #: for a pooled index set (``pool=true``): the number of pairs each relation contributed
    #: (before a pair present in two relations is counted once)
    counts: dict | None = None
    #: for a pooled index set: ``(label, pairs)`` of each relation, so that the counts can be
    #: redone after pairs without a recorded relative are dropped
    parts: list | None = None

    @property
    def n(self) -> int:
        return int(self.ids.size if self.kind == "individual" else self.a.size)


def individual_units(ctx) -> Units:
    return Units("individual", ids=ctx.ids)


def _items(value) -> tuple[list, bool]:
    """Relation items with sets expanded; whether the result is indexed by relation."""
    out, level = [], False
    for item in parse_pairs(value):
        if isinstance(item, str) and item in RELATION_SETS:
            out.extend(RELATION_SETS[item])
            level = True
        elif isinstance(item, str):
            out.append(get_relation(item).name)
        else:
            lin, n_o, chains, ci, cj = item["path"]
            out.append(PathSignature(lin, n_o, tuple(map(tuple, chains)), ci, cj))
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq, level or len(uniq) > 1


def _enumerate(ctx, item, restrict, options) -> np.ndarray:
    ped = ctx.pedigree
    if isinstance(item, PathSignature):
        return enumerate_relation(ped, item, restrict)
    rel = get_relation(item)
    if not rel.sampled:
        return enumerate_relation(ped, item, restrict)
    kw = {"rng": ctx.stream(f"quantities:pairs:{rel.name}", int(options.get("seed_key", 0)))}
    if "n_pairs" in options:
        kw["n_pairs"] = int(options["n_pairs"])
    if rel.name == "unrelated" and "depth" in options:
        kw["depth"] = int(options["depth"])
    return enumerate_relation(ped, item, restrict, **kw)


def default_members(item) -> str:
    """The membership of a relation when the request gives none (``anchored`` if it spans
    generations, else ``both``)."""
    return "anchored" if spans_generations(item) else "both"


def _pairs(ctx, item, members: str | None, options, symmetric: bool) -> np.ndarray:
    ids = ctx.ids
    members = members or default_members(item)
    if members == "both":
        return _enumerate(ctx, item, ids, options)
    n = ctx.n_population
    if members == "anchored":
        pairs = _enumerate(ctx, item, None, options)
        inside = np.zeros(n, dtype=bool)
        inside[ids] = True
        ia, ib = inside[pairs[:, 0]], inside[pairs[:, 1]]
        if symmetric:
            flip = ia & ~ib
            pairs = pairs.copy()
            pairs[flip] = pairs[flip, ::-1]
            return np.ascontiguousarray(pairs[ia | ib])
        return np.ascontiguousarray(pairs[ib])
    if members == "parents":
        par = ctx.parents(ids)
        ok = (par[:, 0] >= 0) & (par[:, 1] >= 0)
        par = par[ok]
        couples = np.unique(np.minimum(par[:, 0], par[:, 1]) * n + np.maximum(par[:, 0], par[:, 1]))
        pairs = _enumerate(ctx, item, np.unique(par.ravel()), options)
        key = np.minimum(pairs[:, 0], pairs[:, 1]) * n + np.maximum(pairs[:, 0], pairs[:, 1])
        return np.ascontiguousarray(pairs[np.isin(key, couples)])
    raise ValueError(f"members is one of {MEMBERS}, got {members!r}")


def _pooled(ctx, items, members, options) -> Units:
    """One index set from the pairs of every item: unordered duplicates dropped (the first
    occurrence kept), symmetric (double entry applies) only when every relation is."""
    parts, counts, syms = [], {}, []
    for item in items:
        if isinstance(item, PathSignature):
            label, sym = signature_name(item), item.proband_A_case == item.proband_B_case
        else:
            rel = get_relation(item)
            label, sym = rel.name, rel.symmetric
        key = ("pairs", repr(item), members, options.get("n_pairs"), options.get("depth"),
               options.get("seed_key", 0))
        pairs = ctx.cached(key, lambda: _pairs(ctx, item, members, options, sym))
        counts[label] = int(pairs.shape[0])
        parts.append(pairs)
        syms.append(sym)
    allp = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int64)
    n = np.int64(ctx.n_population)
    lo, hi = np.minimum(allp[:, 0], allp[:, 1]), np.maximum(allp[:, 0], allp[:, 1])
    _, first = np.unique(lo * n + hi, return_index=True)
    allp = allp[np.sort(first)]
    return Units("pair", a=allp[:, 0], b=allp[:, 1], relation=None, label="pooled",
                 symmetric=all(syms), sampled=False, counts=counts,
                 parts=[(lab, p) for lab, p in zip(counts, parts)])


def pair_units(ctx, value, options) -> tuple[list[Units], bool]:
    """The pair index sets of a ``pairs=`` value, and whether they form a relation index."""
    members = options.get("members")
    if members is not None and members not in MEMBERS:
        raise ValueError(f"members is one of {MEMBERS}, got {members!r}")
    items, level = _items(value)
    if options.get("pool"):
        return [_pooled(ctx, items, members, options)], False
    out = []
    for item in items:
        if isinstance(item, PathSignature):
            name, label, sym, sampled = None, signature_name(item), \
                item.proband_A_case == item.proband_B_case, False
        else:
            rel = get_relation(item)
            name, label, sym, sampled = rel.name, rel.name, rel.symmetric, rel.sampled
        key = ("pairs", repr(item), members, options.get("n_pairs"), options.get("depth"),
               options.get("seed_key", 0))
        pairs = ctx.cached(key, lambda: _pairs(ctx, item, members, options, sym))
        out.append(Units("pair", a=pairs[:, 0], b=pairs[:, 1], relation=name, label=label,
                         symmetric=sym, sampled=sampled))
    return out, level
