"""Traversal, relationship paths and pedigree kinship over the global table of individuals.

The beta keeps every individual of every generation in one table (design section 4.7): row
``i`` is global individual ``i``, with ``mother[i]`` and ``father[i]`` global indices (-1 for
founders or unknown parents) and ``generation[i]``. :class:`Pedigree` builds O(N) traversal
structures on those arrays and nothing larger: an offspring index (CSR), a mate graph (CSR)
and a key per parent couple. Nothing here builds an all-pairs structure.

Relationships follow the ``relative_covariance`` writeup (see
:mod:`popstatgensim.theory.relatives` for the vocabulary). :meth:`Pedigree.relate` lists
every path between two individuals with at most one mating chain, within a depth limit, as
:class:`Path` objects carrying a :class:`~popstatgensim.theory.relatives.PathSignature`, and
labels the pair two ways that are kept separate on purpose:

* the **label**: a parameter-free rule (fewest total steps, fixed tie-breaks), so a pair's
  name is stable and reproducible;
* the **dominant path** (only when ``rho_y`` and ``rho_g`` are given): the path with the
  largest predicted phenotypic correlation at the measured parameters. Every factor of a path
  product lies in [0, 1], so this is the writeup's ``Dominant-path`` approximation.

When the two disagree the result says so (``label_agrees``) rather than resolving it, because
across step types the ordering moves with the parameters: full sibs carry ``(1+rho_g)/2``
while step sibs carry ``rho_g ((1+rho_y)/2)^2``.

Path rules (the writeup's, made operational):

1. A path is ``A``'s lineal chain, then a mating chain, then ``B``'s lineal chain; either
   lineal chain may be empty, and with no mating chain the path is a single lineal chain
   (``A`` is an ancestor or descendant of ``B``) or ``A == B``. No individual repeats.
2. A lineal chain walked **up** from its proband (the proband is a *sink*) descends from the
   mating chain, an out-edge. The mating chain must then contain both parents of the chain's
   second-oldest individual ``c``, and its end individual must be the "outer" parent: the
   first mating crossed is ``c``'s parents' own mating.
3. A lineal chain walked **down** (the proband is a *source*) enters the mating chain at a
   single individual; no further condition. A proband on the mating chain itself is
   *terminal-mating*.
4. A chain of one mating feeding exactly one descending lineal chain, ``(N_mu, N_o) =
   (1, 1)``, is excluded: it *is* that descent, already counted as a meiosis.
5. Two lineal chains meeting at a common ancestor or a common descendant are not a path:
   collateral relatives are joined through the mating chain of the ancestral couple.

Sibling classes under non-monogamy follow from rules 1-2 (the alpha's "sibling ladder"):
children of the same couple are full siblings (chain of 1 mating between the two parents);
children sharing one parent are half siblings (chain ``Q1 -- P -- Q2``, 2 matings); children
of two couples joined by one further mating are step siblings (3 matings); and so on. A
couple is a pair of parents, so two unions of the same couple produce full siblings.

Kinship is the classical pedigree (expected) kinship coefficient, computed exactly for arrays
of pairs (:meth:`Pedigree.kinship`) or as a sparse matrix for a set of individuals
(:meth:`Pedigree.kinship_matrix`), relative to a base generation whose members are treated as
unrelated and non-inbred.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..theory.relatives import PathSignature, predicted_corr, predicted_cov, signature_name

__all__ = ["Pedigree", "Path", "Relationship"]

_CASE = {1: "sink", -1: "source", 0: "terminal_mating"}


def _as_index(x: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.int64).ravel())
    return arr


def _csr(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR adjacency (indptr, indices) of edges ``src -> dst``; neighbours sorted per row."""
    order = np.lexsort((dst, src))
    indices = np.ascontiguousarray(dst[order])
    counts = np.bincount(src, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, indices


def _expand_csr(indptr: np.ndarray, indices: np.ndarray,
                nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each ``nodes[k]``, its CSR neighbours. Returns (row k of each neighbour, neighbour)."""
    starts = indptr[nodes]
    counts = indptr[nodes + 1] - starts
    total = int(counts.sum())
    rows = np.repeat(np.arange(nodes.size, dtype=np.int64), counts)
    offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return rows, indices[np.repeat(starts, counts) + offs]


def _rows_distinct(cols: np.ndarray) -> np.ndarray:
    """(r, k) int array -> (r,) bool, True where the k entries of a row are all distinct."""
    if cols.shape[1] < 2 or cols.shape[0] == 0:
        return np.ones(cols.shape[0], dtype=bool)
    s = np.sort(cols, axis=1)
    return np.all(s[:, 1:] != s[:, :-1], axis=1)


@dataclass(frozen=True)
class Path:
    """One path between two probands.

    Attributes
    ----------
    signature : PathSignature
        What the covariance predictor needs.
    nodes : tuple of int
        Every individual on the path from ``A`` to ``B``, in order.
    steps_a, steps_b : int
        Length of each proband's lineal chain, signed: positive when walked up from the
        proband (the proband is a sink), negative when walked down (a source), zero when the
        proband is on the mating chain (or, for a purely lineal path, ``steps_b = 0``).
    n_mu : int
        Matings crossed (0 for a lineal path or ``A == B``).
    """

    signature: PathSignature
    nodes: tuple[int, ...]
    steps_a: int
    steps_b: int
    n_mu: int

    @property
    def name(self) -> str:
        """Conventional or systematic name of the signature."""
        return signature_name(self.signature)


@dataclass(frozen=True)
class Relationship:
    """What :meth:`Pedigree.relate` reports about a pair.

    Attributes
    ----------
    a, b : int
        The probands.
    paths : tuple of Path
        Every path found (above the correlation floor when parameters were given), ordered
        by decreasing predicted correlation when parameters were given, else by label key.
    corrs : tuple of float or None
        Predicted phenotypic correlation of each path, when parameters were given.
    label : Path or None
        The parameter-free label: fewest total steps, fixed tie-breaks.
    dominant : Path or None
        The path with the largest predicted correlation (parameters given), else the label.
    cov, corr : float
        Predicted phenotypic covariance and correlation of the dominant path; 0 when
        unrelated, NaN when no parameters were given.
    label_agrees : bool
        Whether the label and the dominant path have the same signature key.
    """

    a: int
    b: int
    paths: tuple[Path, ...]
    corrs: tuple[float, ...] | None
    label: Path | None
    dominant: Path | None
    cov: float
    corr: float
    label_agrees: bool = True

    @property
    def related(self) -> bool:
        return self.dominant is not None

    @property
    def signature(self) -> PathSignature | None:
        return self.dominant.signature if self.dominant is not None else None

    @property
    def name(self) -> str:
        """Name of the dominant path's signature, or ``'unrelated'``."""
        return self.dominant.name if self.dominant is not None else "unrelated"

    @property
    def label_name(self) -> str:
        return self.label.name if self.label is not None else "unrelated"

    @property
    def signatures(self) -> tuple[PathSignature, ...]:
        """Distinct signatures among ``paths`` (by key and rounds), in ``paths`` order."""
        seen, out = set(), []
        for p in self.paths:
            k = (p.signature.key, p.signature.mating_round_ids)
            if k not in seen:
                seen.add(k)
                out.append(p.signature)
        return tuple(out)


class Pedigree:
    """Pedigree of a population over all generations, on global int64 indices.

    Parameters
    ----------
    mother, father : (n,) int
        Global index of each individual's parents, -1 when unknown (founders).
    generation : (n,) int
        Generation of each individual. Every known parent must be in a strictly earlier
        generation than its child (this is what makes the meiosis graph acyclic and the
        kinship recursion valid).
    sex : (n,) int, optional
        0 female, 1 male. When given, mothers must be female and fathers male.
    union : (n,) int, optional
        Index of the mating that produced each individual (-1 for founders). Validated: two
        individuals with the same union must have the same parents.
    mates : (u, 2) int, optional
        Every mating as a pair of global indices, including matings with no offspring (they
        carry step relationships). Parent couples are always mates, and are added when
        missing. When omitted the mate graph is the set of parent couples.
    mate_round : (u,) int, optional
        Matching round of each row of ``mates`` (0 = first round), needed to score chains
        that cross rounds (DECISIONS D-0014). Requires ``mates``, which must then contain
        every parent couple. Omitted: every mating is round 0.

    Notes
    -----
    A couple mated more than once (two union rows) is one mate edge, keeping its earliest
    round. Memory is O(n + u).
    """

    def __init__(self, mother, father, generation, sex=None, union=None, *,
                 mates=None, mate_round=None) -> None:
        mother = _as_index(mother, "mother")
        father = _as_index(father, "father")
        generation = np.ascontiguousarray(np.asarray(generation, dtype=np.int32).ravel())
        n = mother.size
        if father.size != n or generation.size != n:
            raise ValueError("mother, father and generation must have the same length.")
        for name, par in (("mother", mother), ("father", father)):
            if np.any((par < -1) | (par >= n)):
                raise ValueError(f"{name} must hold -1 or a global index in [0, {n}).")
            known = par >= 0
            if np.any(par[known] == np.flatnonzero(known)):
                raise ValueError(f"an individual cannot be its own {name}.")
            if np.any(generation[par[known]] >= generation[known]):
                raise ValueError(
                    f"every known {name} must be in a strictly earlier generation than "
                    "the child."
                )
        both = (mother >= 0) & (father >= 0)
        if np.any(mother[both] == father[both]):
            raise ValueError("mother and father of an individual must differ.")

        self.n = int(n)
        self.mother = mother
        self.father = father
        self.generation = generation

        if sex is not None:
            sex = np.ascontiguousarray(np.asarray(sex, dtype=np.int8).ravel())
            if sex.size != n:
                raise ValueError("sex must have one entry per individual.")
            if np.any(sex[mother[mother >= 0]] != 0) or np.any(sex[father[father >= 0]] != 1):
                raise ValueError("mothers must have sex 0 (female) and fathers sex 1 (male).")
        self.sex = sex

        if union is not None:
            union = _as_index(union, "union")
            if union.size != n:
                raise ValueError("union must have one entry per individual.")
            has = union >= 0
            if has.any():
                u = union[has]
                order = np.argsort(u, kind="stable")
                us = u[order]
                same = us[1:] == us[:-1]
                for par in (mother[has][order], father[has][order]):
                    if np.any(same & (par[1:] != par[:-1])):
                        raise ValueError("individuals sharing a union must share both parents.")
        self.union = union

        # offspring index (CSR): parent -> children, children sorted
        src = np.concatenate([mother[mother >= 0], father[father >= 0]])
        dst = np.concatenate([np.flatnonzero(mother >= 0), np.flatnonzero(father >= 0)])
        self._off_indptr, self._off_indices = _csr(src, dst.astype(np.int64), n)

        # couple key per individual (unordered pair of parents), -1 when a parent is unknown
        lo = np.minimum(mother, father)
        hi = np.maximum(mother, father)
        self._couple = np.where(both, lo * n + hi, -1).astype(np.int64)
        self._couple_order = np.argsort(self._couple, kind="stable")
        self._couple_sorted = self._couple[self._couple_order]

        self._build_mates(mates, mate_round, lo[both], hi[both])

    # -- construction -------------------------------------------------------------------

    def _build_mates(self, mates, mate_round, couple_lo, couple_hi) -> None:
        n = self.n
        if mates is None:
            if mate_round is not None:
                raise ValueError("mate_round requires mates.")
            a, b = couple_lo, couple_hi
            rnd = np.zeros(a.size, dtype=np.int32)
        else:
            m = np.asarray(mates, dtype=np.int64).reshape(-1, 2)
            if np.any((m < 0) | (m >= n)):
                raise ValueError(f"mates must hold global indices in [0, {n}).")
            if np.any(m[:, 0] == m[:, 1]):
                raise ValueError("an individual cannot mate with itself.")
            a, b = np.minimum(m[:, 0], m[:, 1]), np.maximum(m[:, 0], m[:, 1])
            if mate_round is None:
                rnd = np.zeros(a.size, dtype=np.int32)
            else:
                rnd = np.asarray(mate_round, dtype=np.int32).ravel()
                if rnd.size != a.size:
                    raise ValueError("mate_round must have one entry per row of mates.")
                if np.any(rnd < 0):
                    raise ValueError("mate_round must be non-negative.")
            have = np.isin(couple_lo * n + couple_hi, a * n + b)
            if not have.all():
                if mate_round is not None:
                    raise ValueError(
                        "mates must contain every parent couple when mate_round is given "
                        "(the round of a missing couple would be unknown)."
                    )
                a = np.concatenate([a, couple_lo[~have]])
                b = np.concatenate([b, couple_hi[~have]])
                rnd = np.concatenate([rnd, np.zeros((~have).sum(), dtype=np.int32)])
        key = a * n + b
        order = np.lexsort((rnd, key))
        key, rnd = key[order], rnd[order]
        first = np.ones(key.size, dtype=bool)
        first[1:] = key[1:] != key[:-1]
        key, rnd = key[first], rnd[first]
        self.mate_edges = np.ascontiguousarray(np.column_stack([key // n, key % n]))
        self.mate_round = np.ascontiguousarray(rnd)
        self._mate_key = key  # sorted, unique
        e = self.mate_edges
        ids = np.arange(e.shape[0], dtype=np.int64)
        src = np.concatenate([e[:, 0], e[:, 1]])
        dst = np.concatenate([e[:, 1], e[:, 0]])
        eid = np.concatenate([ids, ids])
        order = np.lexsort((dst, src))
        self._mate_nbr = np.ascontiguousarray(dst[order])
        self._mate_eid = np.ascontiguousarray(eid[order])
        counts = np.bincount(src, minlength=n)
        self._mate_indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=self._mate_indptr[1:])

    @classmethod
    def from_individuals(cls, individuals: Any, unions: Any = None) -> "Pedigree":
        """Builds the pedigree from any object with ``mother``, ``father`` and ``generation``.

        ``sex`` and ``union`` are read when present. ``unions``, an object with ``mother`` and
        ``father`` arrays (and optionally ``round``), supplies the mate graph including
        childless matings; when it is given, each individual's ``union`` row is checked
        against its parents.
        """
        mother = np.asarray(individuals.mother)
        father = np.asarray(individuals.father)
        union = getattr(individuals, "union", None)
        mates = mate_round = None
        if unions is not None:
            um = np.asarray(unions.mother, dtype=np.int64)
            uf = np.asarray(unions.father, dtype=np.int64)
            mates = np.column_stack([um, uf])
            rnd = getattr(unions, "round", None)
            mate_round = None if rnd is None else np.asarray(rnd)
            if union is not None:
                u = np.asarray(union, dtype=np.int64)
                has = u >= 0
                if np.any(um[u[has]] != mother[has]) or np.any(uf[u[has]] != father[has]):
                    raise ValueError("individuals' union rows disagree with their parents.")
        return cls(mother, father, individuals.generation,
                   sex=getattr(individuals, "sex", None), union=union,
                   mates=mates, mate_round=mate_round)

    # -- local lookups ------------------------------------------------------------------

    @property
    def n_rounds(self) -> int:
        """Number of matching rounds in the mate graph (1 when there are no matings)."""
        return int(self.mate_round.max()) + 1 if self.mate_round.size else 1

    def parents(self, i: int) -> np.ndarray:
        """Known parents of ``i`` (mother first), as an int64 array of length 0 to 2."""
        p = np.array([self.mother[i], self.father[i]], dtype=np.int64)
        return p[p >= 0]

    def offspring(self, i: int) -> np.ndarray:
        """Children of ``i``, sorted."""
        return self._off_indices[self._off_indptr[i]:self._off_indptr[i + 1]]

    def mates(self, i: int) -> np.ndarray:
        """Mates of ``i``, sorted."""
        return self._mate_nbr[self._mate_indptr[i]:self._mate_indptr[i + 1]]

    def children_of(self, a: int, b: int) -> np.ndarray:
        """Children of the couple ``(a, b)`` in either order, sorted."""
        key = min(a, b) * self.n + max(a, b)
        lo = np.searchsorted(self._couple_sorted, key, "left")
        hi = np.searchsorted(self._couple_sorted, key, "right")
        return np.sort(self._couple_order[lo:hi])

    def couple_key(self, individuals=None) -> np.ndarray:
        """Key of each individual's parent couple (-1 if a parent is unknown); equal keys
        mean full siblings."""
        return self._couple if individuals is None else self._couple[_as_index(individuals, "")]

    def is_mating_forest(self) -> bool:
        """Whether the mate graph has no cycle (the writeup's ``No-mating-loops``)."""
        parent = np.arange(self.n, dtype=np.int64)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        for u, v in self.mate_edges:
            ru, rv = find(int(u)), find(int(v))
            if ru == rv:
                return False
            parent[rv] = ru
        return True

    # -- vectorized traversal -----------------------------------------------------------

    def lineal_paths(self, individuals, steps: int) -> np.ndarray:
        """Every lineal path of exactly ``|steps|`` meioses from each individual.

        Parameters
        ----------
        individuals : (k,) int
            Starting individuals.
        steps : int
            Positive walks up to ancestors, negative walks down to descendants.

        Returns
        -------
        (r, |steps| + 1) int64
            One row per path, from the starting individual to the far end. An ancestor
            reached through two different routes (inbreeding) appears once per route.
        """
        rows = _as_index(individuals, "individuals")[:, None]
        for _ in range(abs(steps)):
            rows = self._extend(rows, steps > 0)
        return np.ascontiguousarray(rows)

    def ancestors(self, individuals, max_depth: int) -> tuple[np.ndarray, np.ndarray]:
        """Ancestors of each individual up to ``max_depth`` meioses.

        Returns
        -------
        pairs : (k, 2) int64
            Rows ``(individual, ancestor)``, sorted, each pair once.
        depth : (k,) int64
            The shortest number of meioses from the individual to that ancestor.
        """
        return self._lineal_pairs(individuals, max_depth, up=True)

    def descendants(self, individuals, max_depth: int) -> tuple[np.ndarray, np.ndarray]:
        """Descendants of each individual down to ``max_depth`` meioses (same layout as
        :meth:`ancestors`: rows ``(individual, descendant)`` with the shortest depth)."""
        return self._lineal_pairs(individuals, max_depth, up=False)

    def _lineal_pairs(self, individuals, max_depth, up):
        ind = _as_index(individuals, "individuals")
        blocks, depths = [], []
        frontier = np.column_stack([ind, ind])  # (origin, current end)
        for d in range(1, max_depth + 1):
            frontier = self._extend(frontier, up)[:, [0, 2]]
            if frontier.shape[0] == 0:
                break
            # routes that reach the same ancestor are merged before walking further
            frontier = np.unique(frontier, axis=0)
            blocks.append(frontier)
            depths.append(np.full(frontier.shape[0], d, dtype=np.int64))
        if not blocks:
            return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
        pairs = np.concatenate(blocks)
        depth = np.concatenate(depths)
        order = np.lexsort((depth, pairs[:, 1], pairs[:, 0]))
        pairs, depth = pairs[order], depth[order]
        first = np.ones(pairs.shape[0], dtype=bool)
        first[1:] = np.any(pairs[1:] != pairs[:-1], axis=1)
        return np.ascontiguousarray(pairs[first]), depth[first]

    def _extend(self, rows: np.ndarray, up: bool) -> np.ndarray:
        """Extends each lineal path (row) by one meiosis up or down."""
        last = rows[:, -1]
        if up:
            nxt = np.column_stack([self.mother[last], self.father[last]]).ravel()
            r = np.repeat(np.arange(rows.shape[0]), 2)
            keep = nxt >= 0
            return np.column_stack([rows[r[keep]], nxt[keep]])
        r, nxt = _expand_csr(self._off_indptr, self._off_indices, last)
        return np.column_stack([rows[r], nxt])

    # -- relationships ------------------------------------------------------------------

    def _ends(self, p: int, max_depth: int) -> list[tuple[tuple[int, ...], int, int]]:
        """Lineal-chain ends of proband ``p``: (nodes p..attach, signed steps, forced next).

        ``forced next`` is the other parent of the chain's second-oldest individual for an
        upward chain (rule 2: the first mating crossed must be that couple's), else -1.
        """
        ends: list[tuple[tuple[int, ...], int, int]] = [((p,), 0, -1)]
        frontier = [(p,)]
        for d in range(1, max_depth + 1):
            nxt = []
            for path in frontier:
                c = path[-1]
                m, f = int(self.mother[c]), int(self.father[c])
                for x, other in ((m, f), (f, m)):
                    if x < 0:
                        continue
                    new = path + (x,)
                    nxt.append(new)
                    ends.append((new, d, other))
            frontier = nxt
            if not frontier:
                break
        frontier = [(p,)]
        for d in range(1, max_depth + 1):
            nxt = []
            for path in frontier:
                for ch in self.offspring(path[-1]):
                    new = path + (int(ch),)
                    nxt.append(new)
                    ends.append((new, -d, -1))
            frontier = nxt
            if not frontier:
                break
        return ends

    def _walks(self, start: int, forced: int, max_mating: int):
        """Simple paths in the mate graph from ``start``: yields (nodes, edge ids)."""
        n = self.n
        if forced >= 0:
            key = min(start, forced) * n + max(start, forced)
            e = int(np.searchsorted(self._mate_key, key))
            stack = [((start, forced), (e,))]
        else:
            stack = [((start,), ())]
        while stack:
            nodes, eids = stack.pop()
            if len(eids) >= 1:
                yield nodes, eids
            if len(eids) >= max_mating:
                continue
            v = nodes[-1]
            lo, hi = self._mate_indptr[v], self._mate_indptr[v + 1]
            for w, e in zip(self._mate_nbr[lo:hi], self._mate_eid[lo:hi]):
                w = int(w)
                if w in nodes:
                    continue
                stack.append((nodes + (w,), eids + (int(e),)))

    def paths(self, a: int, b: int, max_depth: int = 4, max_mating: int = 6) -> list[Path]:
        """Every path between ``a`` and ``b`` with at most one mating chain.

        Parameters
        ----------
        a, b : int
            Global indices of the probands.
        max_depth : int
            Longest lineal chain walked from each proband (meioses), up or down.
        max_mating : int
            Longest mating chain (matings).

        Returns
        -------
        list of Path
            Sorted by the parameter-free label key, then by node sequence.
        """
        a, b = int(a), int(b)
        out: list[Path] = []
        if a == b:
            out.append(Path(PathSignature(0, 0, ()), (a,), 0, 0, 0))
        ends_a = self._ends(a, max_depth)
        ends_b = self._ends(b, max_depth)

        # lineal: b is on one of a's lineal chains
        if a != b:
            for nodes, steps, _ in ends_a:
                if steps != 0 and nodes[-1] == b:
                    case_a, case_b = ("sink", "source") if steps > 0 else ("source", "sink")
                    sig = PathSignature(abs(steps), 0, (), case_a, case_b)
                    out.append(Path(sig, nodes, steps, 0, 0))

        # one mating chain
        by_attach: dict[int, list] = {}
        for nodes, steps, forced in ends_b:
            by_attach.setdefault(nodes[-1], []).append((nodes, steps, forced))
        walk_cache: dict[tuple[int, int], list] = {}
        for nodes_a, steps_a, forced_a in ends_a:
            if steps_a > 0 and forced_a < 0:
                continue  # rule 2 cannot hold: the couple is incomplete
            start = nodes_a[-1]
            ck = (start, forced_a)
            if ck not in walk_cache:
                walk_cache[ck] = list(self._walks(start, forced_a, max_mating))
            for chain, eids in walk_cache[ck]:
                for nodes_b, steps_b, forced_b in by_attach.get(chain[-1], ()):
                    if steps_b > 0 and chain[-2] != forced_b:
                        continue
                    n_mu = len(eids)
                    n_o = int(steps_a > 0) + int(steps_b > 0)
                    if n_mu == 1 and n_o == 1:
                        continue  # rule 4
                    every = nodes_a[:-1] + chain + tuple(reversed(nodes_b[:-1]))
                    if len(set(every)) != len(every):
                        continue  # rule 1
                    rounds = tuple(int(self.mate_round[e]) for e in eids)
                    sig = PathSignature(abs(steps_a) + abs(steps_b), n_o, ((n_mu, n_o),),
                                        _CASE[int(np.sign(steps_a))],
                                        _CASE[int(np.sign(steps_b))],
                                        mating_round_ids=(rounds,))
                    out.append(Path(sig, every, steps_a, steps_b, n_mu))
        out.sort(key=lambda p: (p.signature.label_key, p.nodes))
        return out

    def relate(self, a: int, b: int, max_depth: int = 4, max_mating: int = 6, *,
               rho_y: float | None = None, rho_g: float | None = None,
               V_A: float = 1.0, V_Y: float = 1.0, floor: float = 0.005,
               rho_y_by_round: Mapping[int, float] | str | None = None) -> Relationship:
        """Relationship between ``a`` and ``b``: its paths, its label and its dominant path.

        Parameters
        ----------
        a, b : int
            Global indices.
        max_depth, max_mating : int
            Search limits, as in :meth:`paths`.
        rho_y, rho_g : float, optional
            Measured mate correlations. When both are given, every path is scored with
            :func:`~popstatgensim.theory.relatives.predicted_corr`, paths below ``floor`` are
            dropped, and the dominant path and its covariance are reported. When omitted the
            result is parameter-free: ``dominant`` is the label and ``cov``/``corr`` are NaN.
        V_A, V_Y : float
            Measured additive and phenotypic variance.
        floor : float
            Smallest predicted phenotypic correlation a path must reach to count; a pair
            with no path above it is unrelated.
        rho_y_by_round : mapping or ``"pooled"`` or None
            See :func:`~popstatgensim.theory.relatives.predicted_cov`. With parameters given
            and a pedigree of more than one matching round, ``None`` raises up front.

        Returns
        -------
        Relationship
        """
        paths = self.paths(a, b, max_depth=max_depth, max_mating=max_mating)
        scored = rho_y is not None or rho_g is not None
        if not scored:
            label = paths[0] if paths else None
            return Relationship(int(a), int(b), tuple(paths), None, label, label,
                                math.nan, math.nan, True)
        if rho_y is None or rho_g is None:
            raise ValueError("give both rho_y and rho_g, or neither.")
        if rho_y_by_round is None and self.n_rounds > 1:
            raise ValueError(
                f"This pedigree has {self.n_rounds} matching rounds, whose realized rho_y can "
                "differ, so a mate chain crossing rounds has two different correct targets. "
                "Pass rho_y_by_round={round: realized_rho_y, ...} for the per-round product "
                "(D-0014), or rho_y_by_round='pooled' for the writeup's literal pooled form."
            )
        kept, corrs = [], []
        for p in paths:
            c = float(predicted_corr(p.signature, V_A, V_Y, rho_y, rho_g,
                                     rho_y_by_round=rho_y_by_round))
            if c >= floor:
                kept.append(p)
                corrs.append(c)
        if not kept:
            return Relationship(int(a), int(b), (), (), None, None, 0.0, 0.0, True)
        order = sorted(range(len(kept)),
                       key=lambda k: (-corrs[k], kept[k].signature.label_key, kept[k].nodes))
        kept = [kept[k] for k in order]
        corrs = [corrs[k] for k in order]
        dominant = kept[0]
        label = min(kept, key=lambda p: (p.signature.label_key, p.nodes))
        cov = float(predicted_cov(dominant.signature, V_A, rho_y, rho_g, phenotypic=True,
                                  rho_y_by_round=rho_y_by_round))
        return Relationship(int(a), int(b), tuple(kept), tuple(corrs), label, dominant,
                            cov, cov / V_Y, label.signature.key == dominant.signature.key)

    # -- kinship --------------------------------------------------------------------------

    def kinship(self, a, b, base_generation: int | None = None) -> np.ndarray:
        """Pedigree (expected) kinship coefficient of each pair ``(a[k], b[k])``.

        Parameters
        ----------
        a, b : (k,) int
            Global indices; broadcast against each other.
        base_generation : int, optional
            Individuals of this generation or earlier are treated as unrelated and
            non-inbred (kinship 1/2 with themselves, 0 with anyone else). Default: none, so
            only true founders are.

        Returns
        -------
        (k,) float64
            ``phi(a, b)``: the probability that alleles drawn at random from ``a`` and ``b``
            are IBD. ``phi(i, i) = (1 + F_i)/2``.

        Notes
        -----
        The classical recursion, expanding the member of the later generation into its
        parents, run on all pairs at once with duplicate terms merged at every step, so
        the work is bounded by the number of distinct ancestor pairs rather than by the
        number of routes.
        """
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        shape = a.shape
        a, b = a.ravel(), b.ravel()
        base = -1 if base_generation is None else int(base_generation)
        out = np.zeros(a.size, dtype=np.float64)
        q = np.arange(a.size, dtype=np.int64)
        w = np.ones(a.size, dtype=np.float64)
        gen, mo, fa = self.generation, self.mother, self.father
        while q.size:
            ga, gb = gen[a], gen[b]
            swap = gb > ga
            a, b = np.where(swap, b, a), np.where(swap, a, b)
            ga = np.maximum(ga, gb)
            level = ga.max()
            act = ga == level
            if level <= base:
                same = a == b
                np.add.at(out, q[same], 0.5 * w[same])
                break
            qa, aa, ba, wa = q[act], a[act], b[act], w[act]
            q, a, b, w = q[~act], a[~act], b[~act], w[~act]
            same = aa == ba
            np.add.at(out, qa[same], 0.5 * wa[same])
            # self term: + 1/2 phi(mother, father)
            s_ok = same & (mo[aa] >= 0) & (fa[aa] >= 0)
            new_q = [qa[s_ok]]
            new_a = [mo[aa[s_ok]]]
            new_b = [fa[aa[s_ok]]]
            new_w = [0.5 * wa[s_ok]]
            # different: 1/2 phi(mother, b) + 1/2 phi(father, b)
            for par in (mo, fa):
                ok = ~same & (par[aa] >= 0)
                new_q.append(qa[ok])
                new_a.append(par[aa[ok]])
                new_b.append(ba[ok])
                new_w.append(0.5 * wa[ok])
            q = np.concatenate([q, *new_q])
            a = np.concatenate([a, *new_a])
            b = np.concatenate([b, *new_b])
            w = np.concatenate([w, *new_w])
            if q.size:
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                order = np.lexsort((hi, lo, q))
                q, lo, hi, w = q[order], lo[order], hi[order], w[order]
                first = np.ones(q.size, dtype=bool)
                first[1:] = (q[1:] != q[:-1]) | (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
                starts = np.flatnonzero(first)
                w = np.add.reduceat(w, starts)
                q, a, b = q[starts], lo[starts], hi[starts]
        return out.reshape(shape)

    def inbreeding(self, individuals, base_generation: int | None = None) -> np.ndarray:
        """Inbreeding coefficient ``F_i = phi(mother_i, father_i)`` (0 when a parent is unknown
        or the individual is at or before ``base_generation``)."""
        ind = _as_index(individuals, "individuals")
        out = np.zeros(ind.size, dtype=np.float64)
        ok = (self.mother[ind] >= 0) & (self.father[ind] >= 0)
        if base_generation is not None:
            ok &= self.generation[ind] > base_generation
        if ok.any():
            out[ok] = self.kinship(self.mother[ind[ok]], self.father[ind[ok]], base_generation)
        return out

    def kinship_matrix(self, individuals, base_generation: int | None = None):
        """Sparse pedigree kinship matrix among ``individuals``.

        Parameters
        ----------
        individuals : (k,) int
            Global indices; row and column ``r`` of the result is ``individuals[r]``.
        base_generation : int, optional
            As in :meth:`kinship`. For a large cohort, set it a few generations above the
            founders: the number of stored entries grows with the number of ancestors traced
            and with how many cohort members share them.

        Returns
        -------
        scipy.sparse.csr_matrix, (k, k) float64
            ``Phi[r, s] = phi(individuals[r], individuals[s])``; zero entries are not stored.

        Notes
        -----
        Uses the decomposition ``2 Phi = T D T'`` (Henderson): row ``r`` of ``T`` holds the
        expected fraction of the genome ``individuals[r]`` inherits from each ancestor
        (``2^-depth`` summed over routes), and ``D`` the Mendelian-sampling variance of each
        ancestor, ``1 - (2 + F_mother + F_father)/4`` with unknown parents contributing as
        non-inbred founders.
        """
        import scipy.sparse as sp

        ind = _as_index(individuals, "individuals")
        k = ind.size
        base = -1 if base_generation is None else int(base_generation)
        gen, mo, fa = self.generation, self.mother, self.father
        rows, cols, vals = [np.arange(k, dtype=np.int64)], [ind], [np.ones(k)]
        fr, fn, fw = rows[0], ind, vals[0]
        while fr.size:
            live = gen[fn] > base
            fr, fn, fw = fr[live], fn[live], fw[live]
            nr, nn, nw = [], [], []
            for par in (mo, fa):
                ok = par[fn] >= 0
                nr.append(fr[ok])
                nn.append(par[fn[ok]])
                nw.append(0.5 * fw[ok])
            fr, fn, fw = np.concatenate(nr), np.concatenate(nn), np.concatenate(nw)
            if fr.size:
                order = np.lexsort((fn, fr))
                fr, fn, fw = fr[order], fn[order], fw[order]
                first = np.ones(fr.size, dtype=bool)
                first[1:] = (fr[1:] != fr[:-1]) | (fn[1:] != fn[:-1])
                starts = np.flatnonzero(first)
                fw = np.add.reduceat(fw, starts)
                fr, fn = fr[starts], fn[starts]
                rows.append(fr)
                cols.append(fn)
                vals.append(fw)
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        v = np.concatenate(vals)
        anc, cidx = np.unique(c, return_inverse=True)
        T = sp.csr_matrix((v, (r, cidx)), shape=(k, anc.size))
        T.sum_duplicates()

        d = np.ones(anc.size, dtype=np.float64)
        inner = gen[anc] > base
        m_a, f_a = mo[anc], fa[anc]
        parents = np.unique(np.concatenate([m_a[inner & (m_a >= 0)], f_a[inner & (f_a >= 0)]]))
        F = self.inbreeding(parents, base_generation)
        for par in (m_a, f_a):
            ok = inner & (par >= 0)
            d[ok] -= 0.25 * (1.0 + F[np.searchsorted(parents, par[ok])])
        A =(T @ sp.diags(d) @ T.T).tocsr()
        A.eliminate_zeros()
        return (0.5 * A).tocsr()
