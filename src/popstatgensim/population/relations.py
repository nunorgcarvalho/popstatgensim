"""The registry of relations: named kinds of pairs of individuals.

A :class:`Relation` has a name, whether it is symmetric, what the roles ``i`` and ``j`` of a pair
mean, an enumerator over a :class:`~popstatgensim.population.pedigree.Pedigree` (the functions
of :mod:`popstatgensim.population.relatives`) and, where it has one, its
:class:`~popstatgensim.theory.relatives.PathSignature`. Names follow the writeup: *mates*, not
spouses.

Symmetric relations list each pair once as ``(lo, hi)``; a statistic of two different values over
a symmetric relation uses both orders (double entry). Ordered relations list ``(i, j)`` with the
roles below (the ancestor is ``i`` for lineal relations, the aunt or uncle for avuncular ones).

For ``mates`` the pair is ``(lo, hi)`` by index: the pedigree records no required sex for the
members of a mating (same-sex matings are allowed), so a ``(female, male)`` order is not applied.

:data:`RELATION_SETS` are shortcuts (``nuclear_family``, ``close_family``, ``named``).
:func:`enumerate_relation` takes a name or a ``PathSignature``; any signature is a relation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..theory.relatives import PathSignature
from . import relatives as R
from .pedigree import Pedigree

__all__ = ["Relation", "RELATIONS", "RELATION_SETS", "get_relation", "relation_names",
           "enumerate_relation"]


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
    """

    name: str
    symmetric: bool
    role_i: str
    role_j: str
    enumerate: Callable[..., np.ndarray]
    signature: PathSignature | None = None


def _self(ped: Pedigree, individuals=None) -> np.ndarray:
    ind, _ = R._members(ped, individuals)
    return np.column_stack([ind, ind])


def _rel(name, fn, signature, *, symmetric=True, roles=("member", "member")) -> Relation:
    return Relation(name, symmetric, roles[0], roles[1], fn, signature)


_PS = PathSignature
RELATIONS: dict[str, Relation] = {r.name: r for r in (
    _rel("mates", R.mates, _PS(0, 0, ((1, 0),), "terminal_mating", "terminal_mating")),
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
)}

#: Named shortcuts: a relation set is a tuple of relation names.
RELATION_SETS: dict[str, tuple[str, ...]] = {
    "nuclear_family": ("mates", "parent_offspring", "full_siblings"),
}
RELATION_SETS["close_family"] = RELATION_SETS["nuclear_family"] + (
    "half_siblings", "grandparent_grandchild", "avuncular", "first_cousins")
RELATION_SETS["named"] = tuple(n for n in RELATIONS if n != "self")

_CASE_SIGN = {"sink": 1, "source": -1, "terminal_mating": 0}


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


def enumerate_relation(ped: Pedigree, spec: str | PathSignature, individuals=None) -> np.ndarray:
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
        predictor treats alike).
    individuals : (k,) int, optional
        Restrict both members to this set.

    Returns
    -------
    (n_pairs, 2) int64
        For a signature, ``a`` takes ``proband_A_case`` and ``b`` ``proband_B_case``; pairs
        are ``(lo, hi)`` when the two cases are the same.
    """
    if isinstance(spec, PathSignature):
        return _enumerate_signature(ped, spec, individuals)
    return get_relation(spec).enumerate(ped, individuals)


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
        raise NotImplementedError("paths with more than one mating chain are not enumerated.")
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
