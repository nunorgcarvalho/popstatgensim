"""Traversal, relationship paths and pedigree kinship over the global table of individuals.

The beta keeps every individual of every generation in one table (design section 4.7): row
``i`` is global individual ``i``, with ``mother[i]`` and ``father[i]`` global indices (-1 for
founders or unknown parents) and ``generation[i]``. :class:`Pedigree` builds O(N) traversal
structures on those arrays and nothing larger: an offspring index (CSR), a mate graph (CSR)
and a key per parent couple. Nothing here builds an all-pairs structure.

Relationships follow the ``relative_covariance`` writeup (see
:mod:`popstatgensim.theory.relatives` for the vocabulary). :meth:`Pedigree.paths` lists every
pedigree path between two individuals within search limits, as :class:`Path` objects made of
:class:`Chain` objects and carrying a :class:`~popstatgensim.theory.relatives.PathSignature`;
:meth:`Pedigree.relate` labels the pair two ways that are kept separate on purpose:

* the **label**: a parameter-free rule (fewest total steps, fixed tie-breaks), so a pair's
  name is stable and reproducible;
* the **dominant path** (only when ``rho_y`` and ``rho_g`` are given): the path with the
  largest predicted phenotypic correlation at the measured parameters. Every factor of a path
  product lies in [0, 1], so this is the writeup's ``Dominant-path`` approximation.

When the two disagree the result says so (``label_agrees``) rather than resolving it, because
across step types the ordering moves with the parameters: full sibs carry ``(1+rho_g)/2``
while step sibs carry ``rho_g ((1+rho_y)/2)^2``.

Path rules (the writeup's ``sec:pedigree-paths``, made operational):

1. A path is a sequence of chains alternating between lineal and mating, each sharing an end
   individual with the next; the first has an end at ``A``, the last at ``B``, and no
   individual repeats. With no mating chain the path is a single lineal chain (``A`` is an
   ancestor or descendant of ``B``) or ``A == B``. A proband on a mating chain is
   *terminal-mating*; otherwise it is the *sink* (youngest) or *source* (oldest) of its
   lineal chain.
2. The chain digraph points from the older chain to the younger: a mating chain points to an
   adjacent lineal chain whose source it holds (an out-edge), and a lineal chain points to the
   mating chain holding its sink. Whenever a mating chain has an out-edge, it must contain
   both parents of the second-oldest individual ``c`` of that lineal chain, with the shared
   individual the "outer" parent: the mating crossed next to it is ``c``'s parents' own.
3. A mating chain of one mating with exactly one out-edge, ``(N_mu, N_o) = (1, 1)``, is
   excluded: it *is* that descent, already counted as a meiosis.
4. Two lineal chains meeting at a common ancestor or a common descendant are not a path:
   collateral relatives are joined through the mating chain of the ancestral couple.

The writeup's own example (``fig:path-example``) has two mating chains; ``max_chains`` sets how
many a search allows (one by default, which covers every named relationship).

Sibling classes under non-monogamy follow from rules 1-2 (the alpha's "sibling ladder"):
children of the same couple are full siblings (chain of 1 mating between the two parents);
children sharing one parent are half siblings (chain ``Q1 -- P -- Q2``, 2 matings); children
of two couples joined by one further mating are step siblings (3 matings); and so on. A
couple is a pair of parents, so two unions of the same couple produce full siblings.

Pairwise pedigree distances and the MRCA machinery: :meth:`Pedigree.mating_distance`
(``d_mu``, the length of the mating chain joining two individuals; ``inf`` across trees of the
mating graph), :meth:`Pedigree.lineal_distance` (``d_lin``), :meth:`Pedigree.mrca` (the
writeup's ``\\hat t_{ij}`` and ``\\widehat{\\mathcal{A}}_{ij}``) and
:meth:`Pedigree.max_mrcas` (the three clauses of the ``Max-MRCAs`` assumption).

Coalescence paths (``sec:ibd-pedigree``): :meth:`Pedigree.coalescence_paths` enumerates the
possible coalescence paths ``\\Cset`` between the alleles of two individuals, as
:class:`CoalescencePath` objects; ``sum 2^-|C| / 4`` over them is the kinship coefficient.

A hand-built pedigree is written as a ``psgs.pedigree/1`` spec (:meth:`Pedigree.from_spec`,
:meth:`Pedigree.to_spec`); its ids become labels (:meth:`Pedigree.index`).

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

__all__ = ["Pedigree", "Path", "Chain", "Relationship", "CoalescencePath", "PEDIGREE_SCHEMA"]

_SEX_CODES = {"F": 0, "f": 0, 0: 0, "M": 1, "m": 1, 1: 1}
#: Schema tag of a hand-built pedigree spec (integration design, section 4.5).
PEDIGREE_SCHEMA = "psgs.pedigree/1"

_CASE = {1: "sink", -1: "source", 0: "terminal_mating"}


def _as_index(x: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.int64).ravel())
    return arr


def _csr(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR adjacency (indptr, indices) of edges ``src -> dst``; neighbors sorted per row."""
    order = np.lexsort((dst, src))
    indices = np.ascontiguousarray(dst[order])
    counts = np.bincount(src, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, indices


def _expand_csr(indptr: np.ndarray, indices: np.ndarray,
                nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each ``nodes[k]``, its CSR neighbors. Returns (row k of each neighbor, neighbor)."""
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
class Chain:
    """One chain of a pedigree path.

    Attributes
    ----------
    kind : str
        ``"lineal"`` or ``"mating"``.
    nodes : tuple of int
        The individuals on the chain, in path order (from proband ``a``'s side to ``b``'s).
    n_o : int
        For a mating chain, its out-degree in the chain digraph: the number of adjacent
        lineal chains whose source (oldest individual) it holds. 0 for a lineal chain.
    ascending : bool or None
        For a lineal chain, True when the path walks it toward ancestors (``nodes[0]`` is its
        sink), False toward descendants (``nodes[0]`` is its source). None for a mating chain.
    """

    kind: str
    nodes: tuple[int, ...]
    n_o: int = 0
    ascending: bool | None = None

    @property
    def length(self) -> int:
        """Edges on the chain: ``d_lin`` of a lineal chain, ``d_mu`` of a mating chain."""
        return len(self.nodes) - 1

    @property
    def source(self) -> int | None:
        """Oldest individual of a lineal chain (None for a mating chain)."""
        if self.kind != "lineal":
            return None
        return self.nodes[-1] if self.ascending else self.nodes[0]

    @property
    def sink(self) -> int | None:
        """Youngest individual of a lineal chain (None for a mating chain)."""
        if self.kind != "lineal":
            return None
        return self.nodes[0] if self.ascending else self.nodes[-1]


@dataclass(frozen=True)
class Path:
    """One pedigree path between two probands (the writeup's ``\\PedPath(i,j)``).

    Attributes
    ----------
    signature : PathSignature
        What the covariance predictor needs.
    nodes : tuple of int
        Every individual on the path from ``a`` to ``b``, in order.
    chains : tuple of Chain
        The chains in path order, alternating lineal and mating; empty for ``a == b``.

    Derived: ``steps_a`` and ``steps_b`` (the length of each proband's lineal chain, signed:
    positive when walked up from the proband, which is then a sink; negative when walked down,
    the proband a source; zero when the proband is on a mating chain, and ``steps_b = 0`` for a
    purely lineal path), ``n_mu`` (matings crossed over all mating chains).
    """

    signature: PathSignature
    nodes: tuple[int, ...]
    chains: tuple[Chain, ...] = ()

    @property
    def name(self) -> str:
        """Conventional or systematic name of the signature."""
        return signature_name(self.signature)

    @property
    def steps_a(self) -> int:
        if not self.chains or self.chains[0].kind != "lineal":
            return 0
        c = self.chains[0]
        return c.length if c.ascending else -c.length

    @property
    def steps_b(self) -> int:
        if len(self.chains) < 2 or self.chains[-1].kind != "lineal":
            return 0
        c = self.chains[-1]
        return -c.length if c.ascending else c.length

    @property
    def n_mu(self) -> int:
        return sum(c.length for c in self.chains if c.kind == "mating")

    @property
    def mating_chains(self) -> tuple[Chain, ...]:
        return tuple(c for c in self.chains if c.kind == "mating")

    @property
    def lineal_chains(self) -> tuple[Chain, ...]:
        return tuple(c for c in self.chains if c.kind == "lineal")

    def digraph(self) -> tuple[tuple, ...]:
        """Edges of the chain digraph, each ``(older, younger)``.

        Chains are numbered by their position in :attr:`chains`; the probands are ``"a"`` and
        ``"b"``. A lineal chain points to the mating chain holding its sink and is pointed to by
        the mating chain holding its source. A proband at the source of its lineal chain points
        to it, one at the sink is pointed to; a proband on a mating chain has no edge (the two
        are of one generation).
        """
        edges: list[tuple] = []
        for k, (c, d) in enumerate(zip(self.chains[:-1], self.chains[1:])):
            lin, mat, li, mi = (c, d, k, k + 1) if c.kind == "lineal" else (d, c, k + 1, k)
            joint = c.nodes[-1]
            edges.append((mi, li) if joint == lin.source else (li, mi))
        if self.chains:
            for who, c, k, end in (("a", self.chains[0], 0, 0),
                                   ("b", self.chains[-1], len(self.chains) - 1, -1)):
                if c.kind != "lineal":
                    continue
                proband = c.nodes[end]
                edges.append((who, k) if proband == c.source else (k, who))
        return tuple(edges)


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


_SIDES = ("m", "p")


@dataclass(frozen=True)
class CoalescencePath:
    """One possible coalescence path between two focal alleles (the writeup's ``\\Cpath``).

    An allele is ``(individual, side)``, with ``side`` ``"m"`` for the allele the individual
    inherited from its mother and ``"p"`` from its father. A transmission chain is the run of
    alleles from its source down to its focal allele (the sink); each step is one meiosis.

    Attributes
    ----------
    source : (int, str)
        The coalescence point: the allele both chains start from.
    chain_a, chain_b : tuple of (int, str)
        The two transmission chains, from the source down to the focal alleles of ``a`` and
        ``b``. They share the source and no other allele.
    """

    source: tuple[int, str]
    chain_a: tuple[tuple[int, str], ...]
    chain_b: tuple[tuple[int, str], ...]

    @property
    def length(self) -> int:
        """``|C|``: the meioses on the two chains."""
        return len(self.chain_a) + len(self.chain_b) - 2

    @property
    def u(self) -> str:
        """Side of ``a``'s focal allele."""
        return self.chain_a[-1][1]

    @property
    def v(self) -> str:
        """Side of ``b``'s focal allele."""
        return self.chain_b[-1][1]

    @property
    def states_a(self) -> tuple[str, ...]:
        """Transmission states of ``chain_a`` from the source down, ``(u_t, ..., u_{t_a})``:
        entry ``k`` says from which parent the ``k``-th allele's carrier received it."""
        return tuple(side for _, side in self.chain_a)

    @property
    def states_b(self) -> tuple[str, ...]:
        return tuple(side for _, side in self.chain_b)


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
        0 female, 1 male, -1 unknown. When given, mothers must be female and fathers male.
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
    labels : sequence of str, optional
        A distinct name per individual (a pedigree built by :meth:`from_spec` keeps the spec's
        ids); :meth:`index` maps names to indices and :meth:`label` back.

    Notes
    -----
    A couple mated more than once (two union rows) is one mate edge, keeping its earliest
    round. Memory is O(n + u).
    """

    def __init__(self, mother, father, generation, sex=None, union=None, *,
                 mates=None, mate_round=None, labels=None) -> None:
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

        if labels is not None:
            labels = tuple(str(x) for x in labels)
            if len(labels) != n:
                raise ValueError("labels must have one entry per individual.")
            if len(set(labels)) != n:
                raise ValueError("labels must be distinct.")
        self.labels = labels
        self._label_index = None if labels is None else {x: k for k, x in enumerate(labels)}
        self._anc_memo: dict = {}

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

    @classmethod
    def from_spec(cls, spec: Mapping) -> "Pedigree":
        """Builds a hand-written pedigree from a ``psgs.pedigree/1`` spec.

        The spec (integration design, section 4.5) is plain JSON::

            {"schema": "psgs.pedigree/1",
             "individuals": [{"id": "A", "generation": 0}, {"id": "B", "generation": 0},
                             {"id": "E", "generation": 1, "mother": "A", "father": "B"}],
             "matings": [["B", "C"]]}

        ``individuals`` lists everyone, each with an ``id`` (a string), an integer
        ``generation`` and optionally ``mother`` and ``father`` (ids of listed individuals; a
        missing parent is unknown). ``matings`` (optional) lists matings without offspring;
        matings with offspring are implied by the parents. Row ``k`` of the pedigree is the
        ``k``-th listed individual, and the ids become :attr:`labels`. Sex is known for
        parents only (mothers female, fathers male), so an id that is a mother in one row and
        a father in another is an error. An optional ``sex`` (``"F"``/``"M"``, or 0/1) per
        individual sets the sex of an individual who is not a parent (and is checked against
        the role of one who is).
        """
        if not isinstance(spec, Mapping):
            raise TypeError("a pedigree spec is a mapping (parsed JSON)")
        if spec.get("schema") != PEDIGREE_SCHEMA:
            raise ValueError(f"a pedigree spec has schema {PEDIGREE_SCHEMA!r}, "
                             f"got {spec.get('schema')!r}")
        extra = set(spec) - {"schema", "individuals", "matings"}
        if extra:
            raise ValueError(f"unknown keys in a pedigree spec: {sorted(extra)}")
        rows = spec.get("individuals")
        if not isinstance(rows, (list, tuple)) or not rows:
            raise ValueError("a pedigree spec needs a non-empty list 'individuals'")
        ids: list[str] = []
        for k, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"individuals[{k}] is not a mapping")
            extra = set(row) - {"id", "generation", "mother", "father", "sex"}
            if extra:
                raise ValueError(f"individuals[{k}]: unknown keys {sorted(extra)}")
            if "id" not in row or "generation" not in row:
                raise ValueError(f"individuals[{k}] needs 'id' and 'generation'")
            if not isinstance(row["id"], str) or not row["id"]:
                raise ValueError(f"individuals[{k}]: id must be a non-empty string")
            g = row["generation"]
            if isinstance(g, bool) or not isinstance(g, (int, np.integer)):
                raise ValueError(f"individual {row['id']!r}: generation must be an integer")
            ids.append(row["id"])
        if len(set(ids)) != len(ids):
            dup = sorted({x for x in ids if ids.count(x) > 1})
            raise ValueError(f"duplicate individual ids: {dup}")
        index = {x: k for k, x in enumerate(ids)}
        n = len(ids)

        def ref(row, key) -> int:
            v = row.get(key)
            if v is None:
                return -1
            if v not in index:
                raise ValueError(f"individual {row['id']!r}: {key} {v!r} is not listed")
            return index[v]

        mother = np.array([ref(r, "mother") for r in rows], dtype=np.int64)
        father = np.array([ref(r, "father") for r in rows], dtype=np.int64)
        generation = np.array([int(r["generation"]) for r in rows], dtype=np.int64)
        both = np.intersect1d(mother[mother >= 0], father[father >= 0])
        if both.size:
            raise ValueError(f"individuals listed both as a mother and as a father: "
                             f"{[ids[k] for k in both]}")
        sex = np.full(n, -1, dtype=np.int8)
        sex[mother[mother >= 0]] = 0
        sex[father[father >= 0]] = 1
        for k, row in enumerate(rows):
            s = row.get("sex")
            if s is None:
                continue
            if s not in _SEX_CODES:
                raise ValueError(f"individual {row['id']!r}: sex must be 'F', 'M', 0 or 1, "
                                 f"got {s!r}")
            if sex[k] >= 0 and sex[k] != _SEX_CODES[s]:
                raise ValueError(f"individual {row['id']!r}: sex {s!r} contradicts its role "
                                 "as a parent")
            sex[k] = _SEX_CODES[s]
        matings = spec.get("matings") or []
        pairs = []
        for k, m in enumerate(matings):
            if not isinstance(m, (list, tuple)) or len(m) != 2:
                raise ValueError(f"matings[{k}] must be a pair of ids")
            for x in m:
                if x not in index:
                    raise ValueError(f"matings[{k}]: {x!r} is not listed")
            if m[0] == m[1]:
                raise ValueError(f"matings[{k}]: an individual cannot mate with itself")
            pairs.append((index[m[0]], index[m[1]]))
        both_known = (mother >= 0) & (father >= 0)
        couples = np.column_stack([mother[both_known], father[both_known]])
        mates = np.concatenate([couples, np.asarray(pairs, dtype=np.int64).reshape(-1, 2)])
        return cls(mother, father, generation, sex=sex, mates=mates, labels=ids)

    def to_spec(self) -> dict:
        """The ``psgs.pedigree/1`` spec of this pedigree (ids are :attr:`labels`, or the
        indices as strings); ``Pedigree.from_spec(p.to_spec())`` rebuilds it. Mating rounds,
        unions and the sex of non-parents are not part of the spec."""
        ids = self.labels if self.labels is not None else tuple(str(k) for k in range(self.n))
        rows = []
        for k in range(self.n):
            row: dict[str, Any] = {"id": ids[k], "generation": int(self.generation[k])}
            if self.mother[k] >= 0:
                row["mother"] = ids[int(self.mother[k])]
            if self.father[k] >= 0:
                row["father"] = ids[int(self.father[k])]
            rows.append(row)
        couples = set(self._couple[self._couple >= 0].tolist())
        matings = [[ids[int(u)], ids[int(v)]] for u, v in self.mate_edges
                   if int(u) * self.n + int(v) not in couples]
        out: dict[str, Any] = {"schema": PEDIGREE_SCHEMA, "individuals": rows}
        if matings:
            out["matings"] = matings
        return out

    def index(self, ids) -> int | np.ndarray:
        """Global index of a label (or an array of indices for a sequence of labels)."""
        if self._label_index is None:
            raise ValueError("this pedigree has no labels (build it with from_spec or labels=)")
        if isinstance(ids, str):
            if ids not in self._label_index:
                raise KeyError(f"no individual labeled {ids!r}")
            return self._label_index[ids]
        return np.array([self.index(x) for x in ids], dtype=np.int64)

    def label(self, i) -> str | tuple[str, ...]:
        """Label of index ``i`` (a tuple of labels for a sequence; the index as text when the
        pedigree has no labels)."""
        if isinstance(i, (int, np.integer)):
            return self.labels[int(i)] if self.labels is not None else str(int(i))
        return tuple(self.label(int(x)) for x in i)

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

    def _lineal_from(self, x: int, max_depth: int):
        """Lineal chains of 1 to ``max_depth`` meioses starting at ``x``, up then down: yields
        (nodes x..end, ascending)."""
        frontier = [(x,)]
        for _ in range(max_depth):
            nxt = []
            for path in frontier:
                c = path[-1]
                for par in (int(self.mother[c]), int(self.father[c])):
                    if par >= 0:
                        nxt.append(path + (par,))
            for path in nxt:
                yield path, True
            frontier = nxt
            if not frontier:
                break
        frontier = [(x,)]
        for _ in range(max_depth):
            nxt = [path + (int(ch),) for path in frontier for ch in self.offspring(path[-1])]
            for path in nxt:
                yield path, False
            frontier = nxt
            if not frontier:
                break

    def _other_parent(self, child: int, parent: int) -> int:
        """The parent of ``child`` that is not ``parent`` (-1 when unknown)."""
        m, f = int(self.mother[child]), int(self.father[child])
        if parent == m:
            return f
        if parent == f:
            return m
        return -1

    def paths(self, a: int, b: int, max_depth: int = 4, max_mating: int = 6,
              max_chains: int = 1) -> list[Path]:
        """Every pedigree path between ``a`` and ``b`` within the search limits.

        A path alternates lineal and mating chains (module notes); ``max_chains`` bounds the
        number of mating chains, so the default finds the paths with at most one, and
        ``fig:path-example`` of the writeup, with two, needs ``max_chains=2``.

        Parameters
        ----------
        a, b : int
            Global indices of the probands.
        max_depth : int
            Longest lineal chain (meioses), up or down.
        max_mating : int
            Longest mating chain (matings).
        max_chains : int
            Most mating chains on one path (at least 1).

        Returns
        -------
        list of Path
            Sorted by the parameter-free label key, then by node sequence.

        Notes
        -----
        The search walks from ``a`` and joins ``b``'s own lineal chains (computed once) at the
        end of each mating chain, so a path with one mating chain costs what it did before
        multi-chain paths existed. Intermediate chains are searched exhaustively; keep
        ``max_chains`` small on large pedigrees.
        """
        a, b = int(a), int(b)
        if max_chains < 1:
            raise ValueError("max_chains must be at least 1")
        if a == b:
            return [Path(PathSignature(0, 0, ()), (a,), ())]
        out: list[Path] = []
        ends_a = self._ends(a, max_depth)
        for nodes, steps, _ in ends_a:
            if steps != 0 and nodes[-1] == b:
                case_a, case_b = ("sink", "source") if steps > 0 else ("source", "sink")
                sig = PathSignature(abs(steps), 0, (), case_a, case_b)
                out.append(Path(sig, nodes, (Chain("lineal", nodes, 0, steps > 0),)))

        by_attach: dict[int, list] = {}
        for nodes, steps, forced in self._ends(b, max_depth):
            if a not in nodes:
                by_attach.setdefault(nodes[-1], []).append((nodes, steps, forced))
        walk_cache: dict[tuple[int, int], list] = {}

        def walks(start: int, forced: int) -> list:
            ck = (start, forced)
            if ck not in walk_cache:
                walk_cache[ck] = list(self._walks(start, forced, max_mating))
            return walk_cache[ck]

        def finish(prefix: list, visited: set, chain: tuple, eids: tuple, out_start: bool):
            for nodes_b, steps_b, forced_b in by_attach.get(chain[-1], ()):
                if steps_b > 0 and chain[-2] != forced_b:
                    continue  # rule 2 at b's lineal chain
                n_o = int(out_start) + int(steps_b > 0)
                if len(eids) == 1 and n_o == 1:
                    continue  # rule 4
                tail = tuple(reversed(nodes_b[:-1]))
                if visited.intersection(chain[1:]) or visited.intersection(tail) \
                        or set(chain).intersection(tail):
                    continue  # rule 1
                chains = prefix + [self._mating_chain(chain, eids, n_o)]
                if steps_b != 0:
                    chains.append(Chain("lineal", (chain[-1],) + tail, 0, steps_b < 0))
                out.append(self._make_path(chains))

        def grow(prefix: list, visited: set, x: int, forced: int, out_start: bool, used: int):
            for chain, eids in walks(x, forced):
                if visited.intersection(chain[1:]):
                    continue
                finish(prefix, visited, chain, eids, out_start)
                if used + 1 >= max_chains or b in chain:
                    continue
                seen = visited.union(chain)
                y = chain[-1]
                for lin, up in self._lineal_from(y, max_depth):
                    if b in lin or seen.intersection(lin[1:]):
                        continue
                    if up:
                        n_o, nxt_forced = int(out_start), self._other_parent(lin[-2], lin[-1])
                        if nxt_forced < 0:
                            continue  # the next mating chain cannot hold both parents
                    else:
                        if chain[-2] != self._other_parent(lin[1], y):
                            continue  # rule 2: this chain must hold both parents of lin[1]
                        n_o, nxt_forced = int(out_start) + 1, -1
                    if len(eids) == 1 and n_o == 1:
                        continue  # rule 4
                    chains = prefix + [self._mating_chain(chain, eids, n_o),
                                       Chain("lineal", lin, 0, up)]
                    grow(chains, seen.union(lin), lin[-1], nxt_forced, up, used + 1)

        for nodes_a, steps_a, forced_a in ends_a:
            if b in nodes_a or (steps_a > 0 and forced_a < 0):
                continue  # b is lineal (done above), or rule 2 cannot hold
            prefix = [Chain("lineal", nodes_a, 0, steps_a > 0)] if steps_a != 0 else []
            grow(prefix, set(nodes_a), nodes_a[-1], forced_a, steps_a > 0, 0)
        out.sort(key=lambda p: (p.signature.label_key, p.nodes))
        return out

    def _mating_chain(self, nodes: tuple, eids: tuple, n_o: int) -> tuple[Chain, tuple[int, ...]]:
        """A mating chain and the matching round of each mating it crosses."""
        return Chain("mating", tuple(int(x) for x in nodes), n_o, None), tuple(
            int(self.mate_round[e]) for e in eids)

    @staticmethod
    def _make_path(chains: list) -> Path:
        """A Path from its chains (mating chains given as (Chain, rounds))."""
        flat, rounds = [], []
        for c in chains:
            if isinstance(c, tuple):
                c, r = c
                rounds.append(r)
            flat.append(c)
        nodes = list(flat[0].nodes)
        for c in flat[1:]:
            nodes.extend(c.nodes[1:])
        first, last = flat[0], flat[-1]

        def case(c: Chain, at_start: bool) -> str:
            if c.kind == "mating":
                return "terminal_mating"
            proband = c.nodes[0] if at_start else c.nodes[-1]
            return "source" if proband == c.source else "sink"

        sig = PathSignature(
            sum(c.length for c in flat if c.kind == "lineal"),
            sum(c.n_o for c in flat if c.kind == "mating"),
            tuple((c.length, c.n_o) for c in flat if c.kind == "mating"),
            case(first, True), case(last, False),
            mating_round_ids=tuple(rounds),
        )
        return Path(sig, tuple(nodes), tuple(flat))

    def relate(self, a: int, b: int, max_depth: int = 4, max_mating: int = 6,
               max_chains: int = 1, *,
               rho_y: float | None = None, rho_g: float | None = None,
               V_A: float = 1.0, V_Y: float = 1.0, floor: float = 0.005,
               rho_y_by_round: Mapping[int, float] | str | None = None) -> Relationship:
        """Relationship between ``a`` and ``b``: its paths, its label and its dominant path.

        Parameters
        ----------
        a, b : int
            Global indices.
        max_depth, max_mating, max_chains : int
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
        paths = self.paths(a, b, max_depth=max_depth, max_mating=max_mating,
                           max_chains=max_chains)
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

    # -- pairwise distances ---------------------------------------------------------------

    def _mate_adjacency(self):
        if not hasattr(self, "_mate_csr"):
            import scipy.sparse as sp

            e = self.mate_edges
            data = np.ones(2 * e.shape[0], dtype=np.int8)
            rows = np.concatenate([e[:, 0], e[:, 1]])
            cols = np.concatenate([e[:, 1], e[:, 0]])
            self._mate_csr = sp.csr_matrix((data, (rows, cols)), shape=(self.n, self.n))
        return self._mate_csr

    def mating_tree(self) -> np.ndarray:
        """Component of the mating graph each individual belongs to (its tree, under the
        writeup's ``No-mating-loops``); an individual with no mate is alone in its own."""
        if not hasattr(self, "_mate_comp"):
            from scipy.sparse.csgraph import connected_components

            self._mate_comp = connected_components(self._mate_adjacency(), directed=False)[1]
        return self._mate_comp

    def mating_distance(self, a, b) -> np.ndarray:
        """Mating distance ``d_mu`` of each pair (the writeup's ``eq:mating-dist``).

        The number of matings on the mating chain joining ``a[k]`` and ``b[k]``: 0 for
        ``a == b``, ``inf`` when they lie in different trees of the mating graph. On a mating
        graph with cycles (``No-mating-loops`` violated) the chain is not unique and this is
        the shortest one.

        Returns
        -------
        (k,) float64
        """
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        shape = a.shape
        a, b = a.ravel(), b.ravel()
        out = np.full(a.size, np.inf)
        out[a == b] = 0.0
        comp = self.mating_tree()
        todo = np.flatnonzero((a != b) & (comp[a] == comp[b]))
        if todo.size:
            from scipy.sparse.csgraph import shortest_path

            G = self._mate_adjacency()
            src, inv = np.unique(a[todo], return_inverse=True)
            step = max(1, int(2e7 // max(self.n, 1)))
            for lo in range(0, src.size, step):
                d = shortest_path(G, directed=False, unweighted=True, indices=src[lo:lo + step])
                d = d.reshape(-1, self.n)
                sel = (inv >= lo) & (inv < lo + step)
                out[todo[sel]] = d[inv[sel] - lo, b[todo[sel]]]
        return out.reshape(shape)

    def mating_chain(self, a: int, b: int) -> tuple[int, ...] | None:
        """The mating chain ``\\Mu(a, b)``: the individuals on the run of mating edges from
        ``a`` to ``b`` (the shortest one when the mating graph has cycles), ``(a,)`` when
        ``a == b``, None when no run of matings joins them."""
        a, b = int(a), int(b)
        if a == b:
            return (a,)
        if self.mating_tree()[a] != self.mating_tree()[b]:
            return None
        prev = {a: -1}
        frontier = [a]
        while frontier and b not in prev:
            nxt = []
            for x in frontier:
                for y in self.mates(x):
                    y = int(y)
                    if y not in prev:
                        prev[y] = x
                        nxt.append(y)
            frontier = nxt
        out = [b]
        while out[-1] != a:
            out.append(prev[out[-1]])
        return tuple(reversed(out))

    def is_ancestor(self, ancestor, descendant) -> np.ndarray:
        """Whether ``ancestor[k]`` is an ancestor of ``descendant[k]`` (a directed run of
        meioses leads from the first to the second; an individual is not its own ancestor)."""
        anc, desc = np.broadcast_arrays(np.asarray(ancestor, dtype=np.int64),
                                        np.asarray(descendant, dtype=np.int64))
        shape = anc.shape
        anc, desc = anc.ravel(), desc.ravel()
        out = np.zeros(anc.size, dtype=bool)
        gen = self.generation
        q = np.flatnonzero(gen[desc] > gen[anc])
        node = desc[q]
        while q.size:
            nq = np.concatenate([q, q])
            nn = np.concatenate([self.mother[node], self.father[node]])
            ok = nn >= 0
            nq, nn = nq[ok], nn[ok]
            ok = gen[nn] >= gen[anc[nq]]
            nq, nn = nq[ok], nn[ok]
            hit = nn == anc[nq]
            out[nq[hit]] = True
            keep = ~hit & ~out[nq] & (gen[nn] > gen[anc[nq]])
            nq, nn = nq[keep], nn[keep]
            if nq.size:
                key = np.unique(np.column_stack([nq, nn]), axis=0)
                q, node = key[:, 0], key[:, 1]
            else:
                q, node = nq, nn
        return out.reshape(shape)

    def lineal_distance(self, a, b) -> np.ndarray:
        """Lineal distance ``d_lin`` of each pair (``eq:lineal-dist``): ``|t_a - t_b|`` when one
        is an ancestor of the other, 0 for ``a == b``, ``inf`` otherwise. (float64)"""
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        gen = self.generation.astype(np.float64)
        lineal = self.is_ancestor(a, b) | self.is_ancestor(b, a)
        out = np.where(lineal, np.abs(gen[a] - gen[b]), np.inf)
        return np.where(a == b, 0.0, out)

    # -- most recent common ancestors -------------------------------------------------------

    def ancestors_or_self(self, i: int, base_generation: int | None = None) -> frozenset:
        """``i`` and every ancestor of ``i`` back to the base generation (an individual at or
        before ``base_generation`` is a founder: its own ancestors are not followed).

        Memoized per base generation; on a large pedigree pass a base generation a few
        generations up, or the sets grow toward whole founder generations.
        """
        base = self._base(base_generation)
        memo = self._anc_memo.setdefault(base, {})
        i = int(i)
        if i in memo:
            return memo[i]
        stack = [i]
        while stack:
            x = stack[-1]
            if x in memo:
                stack.pop()
                continue
            if self.generation[x] <= base:
                memo[x] = frozenset((x,))
                stack.pop()
                continue
            pars = [int(p) for p in (self.mother[x], self.father[x]) if p >= 0]
            missing = [p for p in pars if p not in memo]
            if missing:
                stack.extend(missing)
                continue
            acc = {x}
            for p in pars:
                acc |= memo[p]
            memo[x] = frozenset(acc)
            stack.pop()
        return memo[i]

    def common_ancestors(self, a: int, b: int, base_generation: int | None = None) -> frozenset:
        """Recent common ancestors of ``a`` and ``b``, counting each as its own ancestor (so a
        lineal ancestor of the other is one, and ``a`` is one of ``(a, a)``)."""
        return (self.ancestors_or_self(a, base_generation)
                & self.ancestors_or_self(b, base_generation))

    def mrca(self, a: int, b: int, base_generation: int | None = None
             ) -> tuple[int | None, tuple[int, ...]]:
        """Most recent common ancestors of a pair: ``(t_hat, MRCAs)``.

        ``t_hat`` (the writeup's ``\\hat t_{ij}``) is the most recent generation holding a
        recent common ancestor; the MRCAs (``\\widehat{\\mathcal{A}}_{ij}``) are the common
        ancestors of that generation, sorted. ``{b}`` when ``b`` is an ancestor of ``a``,
        ``{a}`` for ``a == b``; ``(None, ())`` for an unrelated pair.
        """
        common = self.common_ancestors(a, b, base_generation)
        if not common:
            return None, ()
        t_hat = max(int(self.generation[c]) for c in common)
        return t_hat, tuple(sorted(c for c in common if self.generation[c] == t_hat))

    def max_mrcas(self, a: int, b: int, base_generation: int | None = None) -> dict:
        """The ``Max-MRCAs`` assumption for one pair, clause by clause.

        Returns
        -------
        dict
            ``n_mrca``; ``more_than_two`` (clause 1: more than two MRCAs); ``no_shared_child``
            (clause 2: two MRCAs, but ``a`` or ``b`` has no ancestor, itself included, who is
            a child of both); ``stray_ancestor`` (clause 3: a common ancestor that is neither an
            MRCA nor an ancestor of one); ``violated`` (any of the three).
        """
        common = self.common_ancestors(a, b, base_generation)
        _, mrcas = self.mrca(a, b, base_generation)
        n = len(mrcas)
        no_child = False
        if n == 2:
            couple = {int(mrcas[0]), int(mrcas[1])}
            for p in (a, b):
                anc = self.ancestors_or_self(p, base_generation)
                if not any({int(self.mother[x]), int(self.father[x])} == couple for x in anc):
                    no_child = True
        covered: set = set()
        for m in mrcas:
            covered |= self.ancestors_or_self(m, base_generation)
        stray = bool(common - covered)
        out = {"n_mrca": n, "more_than_two": n > 2, "no_shared_child": no_child,
               "stray_ancestor": stray}
        out["violated"] = out["more_than_two"] or no_child or stray
        return out

    def unrelated_mates(self, a: int, b: int, base_generation: int | None = None) -> dict:
        """The ``Unrelated-mates`` assumption as it bears on one pair.

        The document's assumption is that no mate pair of the pedigree shares a recent common
        ancestor. For the pair ``(a, b)`` only the couples that shape its coalescence paths
        matter: the parents of every individual in the pair's recent ancestry from the generation
        of their MRCAs, ``\\hat t_{ij}``, down to the pair itself (``a`` and ``b`` included, every
        ancestor of either at or after ``\\hat t_{ij}``). That window holds the MRCAs, so their
        own parents are in it: an inbred MRCA gives paths sourced above it. A couple outside the
        window (the parents of an ancestor of an MRCA's parents, or of a non-ancestor) does not
        change the pair's paths. A couple is related when its members share a recent common
        ancestor (counting each as its own ancestor, so a parent mated with its own child is
        related), back to the base generation; an individual at or before the base generation is a
        founder, so its parents are not looked at. An unrelated pair has no MRCAs, hence no window
        and no violation.

        Returns
        -------
        dict
            ``n_couples`` (couples in the window), ``n_related`` (of them, related), ``violated``
            (``n_related > 0``).
        """
        a, b = int(a), int(b)
        base = self._base(base_generation)
        t_hat, mrcas = self.mrca(a, b, base_generation)
        if t_hat is None:
            return {"n_couples": 0, "n_related": 0, "violated": False}
        window = self.ancestors_or_self(a, base_generation) | self.ancestors_or_self(b, base_generation)
        couples: set = set()
        for x in window:
            if self.generation[x] < t_hat or self.generation[x] <= base:
                continue
            m, f = int(self.mother[x]), int(self.father[x])
            if m >= 0 and f >= 0:
                couples.add((min(m, f), max(m, f)))
        n_related = sum(1 for m, f in couples if self.common_ancestors(m, f, base_generation))
        return {"n_couples": len(couples), "n_related": n_related, "violated": n_related > 0}

    def relative_class(self, a: int, b: int, base_generation: int | None = None) -> str:
        """``self``, ``lineal``, ``unrelated``, ``half`` (one MRCA), ``full`` (two) or
        ``many_mrcas`` (more than two), from the MRCAs (the writeup's ``Max-MRCAs`` list). The
        class does not say whether the pair also violates clauses 2 or 3 (see
        :meth:`max_mrcas`)."""
        a, b = int(a), int(b)
        if a == b:
            return "self"
        _, mrcas = self.mrca(a, b, base_generation)
        if mrcas in ((a,), (b,)):
            return "lineal"
        return {0: "unrelated", 1: "half", 2: "full"}.get(len(mrcas), "many_mrcas")

    # -- coalescence paths -----------------------------------------------------------------

    def _transmission_chains(self, i: int, side: str, base: int, cap: int) -> dict:
        """Every possible transmission chain ending at allele ``(i, side)``, grouped by source
        allele; each chain is a tuple of alleles from the source down to ``(i, side)``."""
        gen, mo, fa = self.generation, self.mother, self.father
        out: dict = {}
        stack = [((int(i), side),)]
        count = 0
        while stack:
            up = stack.pop()                       # alleles from the sink up to the source
            src = up[-1]
            out.setdefault(src, []).append(tuple(reversed(up)))
            count += 1
            if count > cap:
                raise ValueError(
                    f"more than {cap} possible transmission chains from one allele; pass a "
                    "base_generation closer to the individuals (or raise max_chains)")
            x, s = src
            if gen[x] <= base:
                continue                           # a founder: its alleles are founder alleles
            par = int(mo[x] if s == "m" else fa[x])
            if par >= 0:
                for s2 in _SIDES:
                    stack.append(up + ((par, s2),))
        return out

    def coalescence_paths(self, a: int, b: int, u: str | None = None, v: str | None = None,
                          base_generation: int | None = None, max_chains: int = 200_000
                          ) -> list[CoalescencePath]:
        """Possible coalescence paths between the alleles of ``a`` and ``b`` (``\\Cset``).

        ``eq:possible-cpaths``: the pairs of possible transmission chains, one ending at
        ``a``'s ``u``-side allele and one at ``b``'s ``v``-side allele, that share their source
        and no other allele, over every source generation back to the base generation. With
        ``u`` and ``v`` omitted, the disjoint union over the four sides
        (``eq:possible-cpaths-ind``), so for ``a == b`` each path between the two alleles is
        listed twice (as ``(m, p)`` and as ``(p, m)``) and each allele has its zero-length path
        with itself. ``sum(2^-|C|) / 4`` over the result is the pedigree kinship
        (``eq:kinship-cpaths``), and over one ``(u, v)`` it is ``\\widehat\\Theta^{(uv)}``.

        Parameters
        ----------
        a, b : int
        u, v : {"m", "p"}, optional
            Sides of the focal alleles; give both or neither.
        base_generation : int, optional
            Individuals at or before it are founders (as in :meth:`kinship`).
        max_chains : int
            Guard on the number of transmission chains followed from one allele, which grows
            as ``2^depth``.

        Returns
        -------
        list of CoalescencePath
            Ordered by side pair, then length, then source.
        """
        if (u is None) != (v is None):
            raise ValueError("give both u and v, or neither")
        pairs = [(u, v)] if u is not None else [(x, y) for x in _SIDES for y in _SIDES]
        for x, y in pairs:
            if x not in _SIDES or y not in _SIDES:
                raise ValueError(f"sides are 'm' or 'p', got {x!r}, {y!r}")
        a, b = int(a), int(b)
        base = self._base(base_generation)
        chains: dict = {}

        def get(i, side):
            if (i, side) not in chains:
                chains[(i, side)] = self._transmission_chains(i, side, base, max_chains)
            return chains[(i, side)]

        out: list[CoalescencePath] = []
        for x, y in pairs:
            if (a, x) == (b, y):
                allele = (a, x)
                out.append(CoalescencePath(allele, (allele,), (allele,)))
                continue
            ca, cb = get(a, x), get(b, y)
            found = []
            for src in ca.keys() & cb.keys():
                for t1 in ca[src]:
                    rest = set(t1[1:])
                    for t2 in cb[src]:
                        if rest.isdisjoint(t2[1:]):
                            found.append(CoalescencePath(src, t1, t2))
            found.sort(key=lambda c: (c.length, c.source, c.chain_a, c.chain_b))
            out.extend(found)
        return out

    def coalescence_tally(self, a: int, b: int, base_generation: int | None = None,
                          max_chains: int = 200_000) -> dict[tuple[str, str], tuple[int, float]]:
        """Per side pair ``(u, v)``, the number of possible coalescence paths and the sum of
        ``2^-|C|`` over them (``\\widehat\\Theta^{(uv)}_{ab}``)."""
        out = {(x, y): (0, 0.0) for x in _SIDES for y in _SIDES}
        for c in self.coalescence_paths(a, b, base_generation=base_generation,
                                        max_chains=max_chains):
            n, w = out[(c.u, c.v)]
            out[(c.u, c.v)] = (n + 1, w + 2.0 ** -c.length)
        return out

    # -- kinship --------------------------------------------------------------------------

    def _base(self, base_generation: int | None) -> int:
        """The generation at or before which everyone is a founder (below every individual
        when ``base_generation`` is None)."""
        if base_generation is not None:
            return int(base_generation)
        return int(self.generation.min()) - 1 if self.n else -1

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
        base = self._base(base_generation)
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
        base = self._base(base_generation)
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
