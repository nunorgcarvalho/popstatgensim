"""The registry of relations: named kinds of pairs of individuals.

A :class:`Relation` has a name, whether it is symmetric, what the roles ``i`` and ``j`` of a pair
mean, an enumerator over a :class:`~popstatgensim.population.pedigree.Pedigree` (the functions
of :mod:`popstatgensim.population.relatives`) and, where it has one, its
:class:`~popstatgensim.theory.relatives.PathSignature`. Names follow the writeup.

Symmetric relations list each pair once as ``(lo, hi)``; a statistic of two different values over
a symmetric relation uses both orders (double entry). Ordered relations list ``(i, j)`` with the
roles below (the ancestor is ``i`` for lineal relations, the aunt or uncle for avuncular ones).

``mates`` is symmetric with roles member/member (same-sex matings are allowed in a hand-built
pedigree). Its pairs are *listed* ``(female, male)`` where the pedigree records both sexes and
they differ, and ``(lo, hi)`` otherwise; the order carries no role and matters only to a
statistic computed without double entry (``symmetrize=false`` in `popstatgensim.quantities`),
which then pairs mothers with fathers as the union table does.

Two relations are **sampled** rather than enumerated (``Relation.sampled``): ``unrelated``
(random pairs of members of one generation whose pedigree kinship is zero when ancestors more
than ``depth`` generations up are treated as unrelated founders) and ``random`` (random distinct
pairs of members). Their enumerators take ``rng=`` (required), ``n_pairs=`` (default: as many
pairs as members) and, for ``unrelated``, ``depth=`` (default 3). When a generation has no more
possible pairs than are asked for, all of them are used (no sampling).

``all_pairs`` lists every pair of distinct members (up to :data:`ALL_PAIRS_LIMIT` members); on a
hand-built pedigree a cohort of two named individuals then gives exactly their pair.

:data:`RELATION_SETS` are shortcuts (``nuclear_family``, ``close_family``, ``named``; ``named``
holds the enumerated relations, not ``self``, ``all_pairs`` or the sampled ones). :func:`enumerate_relation`
takes a name or a ``PathSignature``; any signature is a relation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..theory.relatives import PathSignature
from . import relatives as R
from .pedigree import Pedigree

__all__ = ["Relation", "RELATIONS", "RELATION_SETS", "get_relation", "relation_names",
           "enumerate_relation", "ALL_PAIRS_LIMIT", "MULTI_CHAIN_LIMIT", "UNBOUNDED_LAG",
           "relation_lag", "spans_generations"]


@dataclass(frozen=True)
class Relation:
    """One named relation.

    Attributes
    ----------
    name : str
    symmetric : bool
        True when ``(i, j)`` and ``(j, i)`` are the same pair (listed once, ``(lo, hi)``).
    role_i, role_j : str
        What the first and second member of a listed pair are.
    enumerate : callable
        ``(pedigree, individuals=None) -> (n_pairs, 2) int64``.
    signature : PathSignature or None
        The path signature of the relation in its pair order, where it has a single one.
    sampled : bool
        True for a relation whose pairs are drawn at random (``unrelated``, ``random``); its
        enumerator takes ``rng=`` and ``n_pairs=``.
    """

    name: str
    symmetric: bool
    role_i: str
    role_j: str
    enumerate: Callable[..., np.ndarray]
    signature: PathSignature | None = None
    sampled: bool = False


def _self(ped: Pedigree, individuals=None) -> np.ndarray:
    ind, _ = R._members(ped, individuals)
    return np.column_stack([ind, ind])


#: Most members ``all_pairs`` lists every pair of (its pair count grows as the square).
ALL_PAIRS_LIMIT = 5000


def _every_pair(ped: Pedigree, individuals=None) -> np.ndarray:
    """Every pair of distinct members, ``(lo, hi)``: the index set that picks named individuals
    of a hand-built pedigree (a cohort of two gives exactly their pair)."""
    ind, _ = R._members(ped, individuals)
    if ind.size > ALL_PAIRS_LIMIT:
        raise ValueError(f"all_pairs lists every pair of at most {ALL_PAIRS_LIMIT} members, got "
                         f"{ind.size}; restrict the cohort or use a sampled relation (random)")
    a, b = _all_pairs(ind)
    return R._finish(a, b, symmetric=True)


def _mates(ped: Pedigree, individuals=None) -> np.ndarray:
    """Mate pairs listed (female, male) where both sexes are known and differ, else (lo, hi)."""
    pairs = R.mates(ped, individuals)
    if ped.sex is None or pairs.shape[0] == 0:
        return pairs
    flip = (ped.sex[pairs[:, 0]] == 1) & (ped.sex[pairs[:, 1]] == 0)
    if flip.any():
        pairs = pairs.copy()
        pairs[flip] = pairs[flip, ::-1]
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return np.ascontiguousarray(pairs)


def _all_pairs(members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.triu_indices(members.size, k=1)
    return members[a], members[b]


def _draw_pairs(members: np.ndarray, k: int, rng: np.random.Generator, keep=None) -> np.ndarray:
    """Up to ``k`` distinct random (lo, hi) pairs of ``members`` passing ``keep(a, b)``."""
    s = members.size
    if k <= 0 or s < 2:
        return R._EMPTY.copy()
    total = s * (s - 1) // 2
    if total <= 2 * k:                                   # small: take every pair, then subsample
        a, b = _all_pairs(members)
        if keep is not None:
            ok = keep(a, b)
            a, b = a[ok], b[ok]
        if a.size > k:
            pick = np.sort(rng.choice(a.size, size=k, replace=False))
            a, b = a[pick], b[pick]
        return R._finish(a, b, symmetric=True)
    found = np.zeros((0, 2), dtype=np.int64)
    for _ in range(50):
        need = k - found.shape[0]
        if need <= 0:
            break
        m = 2 * need + 16
        x = rng.integers(0, s, size=m)
        y = rng.integers(0, s - 1, size=m)
        y = y + (y >= x)                                   # distinct from x, uniform
        a, b = members[np.minimum(x, y)], members[np.maximum(x, y)]
        if keep is not None:
            ok = keep(a, b)
            a, b = a[ok], b[ok]
        new = np.column_stack([a, b])
        if found.size:
            key_old = found[:, 0] * (members.max() + 1) + found[:, 1]
            key_new = new[:, 0] * (members.max() + 1) + new[:, 1]
            new = new[~np.isin(key_new, key_old)]
        _, first = np.unique(new, axis=0, return_index=True)
        new = new[np.sort(first)][:need]
        found = np.concatenate([found, new])
    return R._finish(found[:, 0], found[:, 1], symmetric=True)


def _sampled_args(rng, n_pairs, n_members):
    if rng is None:
        raise ValueError("a sampled relation needs rng= (a numpy Generator)")
    return n_members if n_pairs is None else int(n_pairs)


def _random(ped: Pedigree, individuals=None, *, rng=None, n_pairs=None) -> np.ndarray:
    """``n_pairs`` random distinct pairs of members (default: as many as members)."""
    ind, _ = R._members(ped, individuals)
    k = _sampled_args(rng, n_pairs, ind.size)
    return _draw_pairs(ind, k, rng)


def _unrelated(ped: Pedigree, individuals=None, *, rng=None, n_pairs=None,
               depth: int = 3) -> np.ndarray:
    """Random pairs of members of one generation with zero pedigree kinship within ``depth``
    generations; pairs are spread over generations in proportion to their possible pairs."""
    ind, _ = R._members(ped, individuals)
    k = _sampled_args(rng, n_pairs, ind.size)
    depth = int(depth)
    if depth < 1:
        raise ValueError("depth must be at least 1")
    gens = ped.generation[ind]
    levels = np.unique(gens)
    sizes = np.array([(gens == g).sum() for g in levels], dtype=np.float64)
    possible = sizes * (sizes - 1) / 2
    if possible.sum() == 0:
        return R._EMPTY.copy()
    share = np.floor(k * possible / possible.sum()).astype(np.int64)
    share[np.argmax(possible)] += k - share.sum()
    blocks = []
    for g, kg in zip(levels, share):
        base = int(g) - depth

        def keep(a, b, base=base):
            return ped.kinship(a, b, base_generation=base if base >= 0 else None) == 0

        blocks.append(_draw_pairs(ind[gens == g], int(kg), rng, keep))
    pairs = np.concatenate(blocks)
    return R._finish(pairs[:, 0], pairs[:, 1], symmetric=True) if pairs.size else R._EMPTY.copy()


def _rel(name, fn, signature, *, symmetric=True, roles=("member", "member"),
         sampled=False) -> Relation:
    return Relation(name, symmetric, roles[0], roles[1], fn, signature, sampled)


_PS = PathSignature
RELATIONS: dict[str, Relation] = {r.name: r for r in (
    _rel("mates", _mates, _PS(0, 0, ((1, 0),), "terminal_mating", "terminal_mating")),
    _rel("parent_offspring", R.parent_offspring, _PS(1, 0, (), "source", "sink"),
         symmetric=False, roles=("parent", "offspring")),
    _rel("mother_offspring", R.mother_offspring, None,
         symmetric=False, roles=("mother", "offspring")),
    _rel("father_offspring", R.father_offspring, None,
         symmetric=False, roles=("father", "offspring")),
    _rel("grandparent_grandchild", R.grandparent_grandchild, _PS(2, 0, (), "source", "sink"),
         symmetric=False, roles=("grandparent", "grandchild")),
    _rel("full_siblings", R.full_siblings, _PS(2, 2, ((1, 2),))),
    _rel("maternal_half_siblings", R.maternal_half_siblings, _PS(2, 2, ((2, 2),))),
    _rel("paternal_half_siblings", R.paternal_half_siblings, _PS(2, 2, ((2, 2),))),
    _rel("half_siblings", R.half_siblings, _PS(2, 2, ((2, 2),))),
    _rel("step_siblings", R.step_siblings, _PS(2, 2, ((3, 2),))),
    _rel("avuncular", R.avuncular, _PS(3, 2, ((1, 2),)),
         symmetric=False, roles=("aunt_or_uncle", "niece_or_nephew")),
    _rel("half_avuncular", R.half_avuncular, _PS(3, 2, ((2, 2),)),
         symmetric=False, roles=("half_aunt_or_uncle", "niece_or_nephew")),
    _rel("first_cousins", R.first_cousins, _PS(4, 2, ((1, 2),))),
    _rel("half_first_cousins", R.half_first_cousins, _PS(4, 2, ((2, 2),))),
    _rel("first_cousins_once_removed", R.first_cousins_once_removed, _PS(5, 2, ((1, 2),)),
         symmetric=False, roles=("older", "younger")),
    _rel("second_cousins", R.second_cousins, _PS(6, 2, ((1, 2),))),
    _rel("parents_of_mates", R.parents_of_mates, _PS(2, 0, ((1, 0),), "source", "source")),
    _rel("self", _self, _PS(0, 0, (), "sink", "sink")),
    _rel("all_pairs", _every_pair, None),
    _rel("unrelated", _unrelated, None, sampled=True),
    _rel("random", _random, None, sampled=True),
)}

#: Named shortcuts: a relation set is a tuple of relation names.
RELATION_SETS: dict[str, tuple[str, ...]] = {
    "nuclear_family": ("mates", "parent_offspring", "full_siblings"),
}
RELATION_SETS["close_family"] = RELATION_SETS["nuclear_family"] + (
    "half_siblings", "grandparent_grandchild", "avuncular", "first_cousins")
RELATION_SETS["named"] = tuple(n for n, r in RELATIONS.items()
                               if n not in ("self", "all_pairs") and not r.sampled)

_CASE_SIGN = {"sink": 1, "source": -1, "terminal_mating": 0}


#: Generations the older member of a named relation can be before the younger one (the member
#: placed as ``j`` of an anchored pair is the younger). A relation not listed has ``sum_N_lin``
#: of its signature as a bound, ``UNBOUNDED_LAG`` when it has none.
_LAG = {
    "mates": 0, "self": 0, "parent_offspring": 1, "mother_offspring": 1, "father_offspring": 1,
    "grandparent_grandchild": 2, "full_siblings": 0, "maternal_half_siblings": 0,
    "paternal_half_siblings": 0, "half_siblings": 0, "step_siblings": 0, "avuncular": 1,
    "half_avuncular": 1, "first_cousins": 0, "half_first_cousins": 0,
    "first_cousins_once_removed": 1, "second_cousins": 0, "parents_of_mates": 0,
    "unrelated": 0, "random": 0,
}

#: The lag of a relation whose members can be any generations apart (``all_pairs``).
UNBOUNDED_LAG = 10 ** 6


def relation_lag(spec) -> int:
    """How many generations before one member the other can be, for a relation name or a
    `PathSignature` (an upper bound: ``sum_N_lin`` for a signature)."""
    if isinstance(spec, PathSignature):
        return int(spec.sum_N_lin)
    rel = get_relation(spec)
    if rel.name in _LAG:
        return _LAG[rel.name]
    return int(rel.signature.sum_N_lin) if rel.signature is not None else UNBOUNDED_LAG


def spans_generations(spec) -> bool:
    """Whether the members of a relation (a name or a `PathSignature`) are in different
    generations: the pairs of such a relation are dated by their younger member (design 3.5), so
    its default membership is ``anchored``. A signature spans generations when its two probands
    sit at different places of the chain digraph (one a sink, the other a source or on a mating),
    or when, both sinks, the path has an odd number of lineal meioses: going up ``a`` and down
    ``b`` generations, the probands are ``a - b`` apart, which has the parity of ``a + b``
    (avuncular, first cousins once removed; audit batch 5, #33). A signature does not record
    ``a`` and ``b`` apart, so one with an even total and probands at different depths (great-
    avuncular) reads as not spanning: give its name or the membership explicitly."""
    if isinstance(spec, PathSignature):
        if spec.proband_A_case != spec.proband_B_case:
            return True
        return spec.proband_A_case == "sink" and spec.sum_N_lin % 2 == 1
    return get_relation(spec).name in _LAG and _LAG[get_relation(spec).name] > 0     # not all_pairs


def relation_names() -> list[str]:
    """Names of the registered relations."""
    return list(RELATIONS)


def get_relation(name: str) -> Relation:
    """The registered relation called ``name`` (case-insensitive)."""
    key = str(name).strip().lower()
    if key not in RELATIONS:
        raise ValueError(f"unknown relation {name!r}; use one of {sorted(RELATIONS)} or a "
                         "PathSignature.")
    return RELATIONS[key]


def enumerate_relation(ped: Pedigree, spec: str | PathSignature, individuals=None,
                       **options) -> np.ndarray:
    """All pairs of a relation among ``individuals``.

    Parameters
    ----------
    ped : Pedigree
    spec : str or PathSignature
        A name in :data:`RELATIONS`, or a signature. A
        signature with no mating chain gives lineal pairs (or ``(i, i)`` for ``self``); one
        with a single mating chain gives every pair joined by a path with that signature,
        over all ways of splitting ``sum_N_lin`` between the two probands (so
        ``(4, 2, ((1, 2),))`` returns first cousins *and* great-avuncular pairs, which the
        predictor treats alike). One with several mating chains is matched pair by pair with
        :meth:`Pedigree.paths` (in any order of its chains, which the predictor ignores), on at
        most :data:`MULTI_CHAIN_LIMIT` members.
    individuals : (k,) int, optional
        Restrict both members to this set.
    **options
        For a sampled relation: ``rng`` (required), ``n_pairs``, ``depth``.

    Returns
    -------
    (n_pairs, 2) int64
        For a signature, ``a`` takes ``proband_A_case`` and ``b`` ``proband_B_case``; pairs
        are ``(lo, hi)`` when the two cases are the same.
    """
    if isinstance(spec, PathSignature):
        if options:
            raise TypeError(f"options {sorted(options)} apply only to sampled relations")
        return _enumerate_signature(ped, spec, individuals)
    rel = get_relation(spec)
    if options and not rel.sampled:
        raise TypeError(f"options {sorted(options)} apply only to sampled relations, not {rel.name!r}")
    return rel.enumerate(ped, individuals, **options)


def _enumerate_signature(ped: Pedigree, sig: PathSignature, individuals) -> np.ndarray:
    ca, cb = sig.proband_A_case, sig.proband_B_case
    if sig.n_mating_chains == 0:
        if sig.sum_N_lin == 0:
            ind, _ = R._members(ped, individuals)
            return np.column_stack([ind, ind]) if (ca, cb) == ("sink", "sink") else R._EMPTY.copy()
        if {ca, cb} != {"sink", "source"}:
            return R._EMPTY.copy()
        pairs = R.lineal(ped, sig.sum_N_lin, individuals)  # (ancestor = source, descendant)
        return pairs if ca == "source" else np.ascontiguousarray(pairs[:, ::-1])
    if sig.n_mating_chains > 1:
        return _enumerate_multi_chain(ped, sig, individuals)
    (n_mu, n_o), = sig.mating_chains
    sa, sb = _CASE_SIGN[ca], _CASE_SIGN[cb]
    if n_o != int(sa > 0) + int(sb > 0):
        raise ValueError(f"signature {sig} is inconsistent: N_o must count its sink probands.")
    blocks = []
    total = sig.sum_N_lin
    for k_a in range(total + 1):
        k_b = total - k_a
        if (k_a == 0) != (sa == 0) or (k_b == 0) != (sb == 0):
            continue
        blocks.append(R.enumerate_paths(ped, sa * k_a, sb * k_b, n_mu, individuals))
    if not blocks:
        return R._EMPTY.copy()
    pairs = np.concatenate(blocks)
    return R._finish(pairs[:, 0], pairs[:, 1], symmetric=(ca == cb))


#: Most members a signature with several mating chains is enumerated over (pair by pair).
MULTI_CHAIN_LIMIT = 400


def _enumerate_multi_chain(ped: Pedigree, sig: PathSignature, individuals) -> np.ndarray:
    ind, _ = R._members(ped, individuals)
    if ind.size > MULTI_CHAIN_LIMIT:
        raise NotImplementedError(
            f"a signature with {sig.n_mating_chains} mating chains is enumerated pair by pair, "
            f"on at most {MULTI_CHAIN_LIMIT} members (got {ind.size}); restrict the cohort")
    want = (sig.sum_N_lin, sig.sum_N_o, tuple(sorted(sig.mating_chains)),
            sig.proband_A_case, sig.proband_B_case)
    limits = dict(max_depth=sig.sum_N_lin, max_chains=sig.n_mating_chains,
                  max_mating=max(n_mu for n_mu, _ in sig.mating_chains))
    a_out, b_out = [], []
    for a in ind.tolist():
        for b in ind.tolist():
            if a == b:
                continue
            for p in ped.paths(a, b, **limits):
                s = p.signature
                if (s.sum_N_lin, s.sum_N_o, tuple(sorted(s.mating_chains)),
                        s.proband_A_case, s.proband_B_case) == want:
                    a_out.append(a)
                    b_out.append(b)
                    break
    if not a_out:
        return R._EMPTY.copy()
    return R._finish(np.array(a_out), np.array(b_out),
                     symmetric=sig.proband_A_case == sig.proband_B_case)
