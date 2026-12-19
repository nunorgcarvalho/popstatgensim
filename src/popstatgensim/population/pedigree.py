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
For many pairs, :meth:`Pedigree.coalescence_tally_pairs` counts and weighs them without listing
them.

None of the pairwise ancestry quantities (kinship, MRCAs, the ``Max-MRCAs`` and
``Unrelated-mates`` checks, coalescence-path counts) expands a pair into ancestor pairs: each
works on the members' own ancestries, which hold at most ``2^(G+1)`` ancestors over ``G``
generations and grow only linearly in ``G`` once they span whole generations (see the notes
on ancestry sweeps in :class:`Pedigree`).

A hand-built pedigree is written as a ``psgs.pedigree/1`` spec (:meth:`Pedigree.from_spec`,
:meth:`Pedigree.to_spec`); its ids become labels (:meth:`Pedigree.index`).

Kinship is the classical pedigree (expected) kinship coefficient, computed exactly for arrays
of pairs (:meth:`Pedigree.kinship`) or as a sparse matrix for a set of individuals
(:meth:`Pedigree.kinship_matrix`), relative to a base generation whose members are treated as
unrelated and non-inbred.

A base generation (``base_generation``, the writeup's ``t_F``) is absolute, an integer
generation, or relative to the latest generation of the pedigree: ``"latest"`` or
``"latest-k"``, ``k`` generations above the youngest (``"latest-3"`` makes the
great-grandparents of the youngest generation the founders, whatever the pedigree's depth).
See :func:`resolve_base_generation`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ..theory.relatives import PathSignature, predicted_corr, predicted_cov, signature_name

__all__ = ["Pedigree", "Path", "Chain", "Relationship", "CoalescencePath", "PEDIGREE_SCHEMA",
           "canonical_base_generation", "resolve_base_generation"]

_RELATIVE_BASE = re.compile(r"^latest(?:-([0-9]+))?$")


def canonical_base_generation(value: Any) -> int | str | None:
    """The canonical form of a ``base_generation``: ``None``; an integer (an absolute
    generation); or ``"latest"`` / ``"latest-k"`` (``k >= 1``), relative to the latest generation
    of the pedigree it is applied to. Spaces are dropped and ``"latest-0"`` is ``"latest"``.
    Anything else is a ``ValueError``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"base_generation is an integer or 'latest-k', got {value!r}")
    if isinstance(value, str):
        text = "".join(value.split())
        m = _RELATIVE_BASE.match(text)
        if m is None:
            try:
                return canonical_base_generation(int(text))
            except ValueError:
                raise ValueError("base_generation is an integer (a generation) or 'latest-k' "
                                 f"(k generations above the latest), got {value!r}") from None
        k = int(m.group(1) or 0)
        return "latest" if k == 0 else f"latest-{k}"
    if isinstance(value, (int, np.integer)) or (isinstance(value, float) and value == int(value)):
        return int(value)
    raise ValueError(f"base_generation is an integer or 'latest-k', got {value!r}")


def resolve_base_generation(value: Any, latest: int) -> int | None:
    """The absolute base generation of ``value`` (see `canonical_base_generation`): ``None`` and
    integers unchanged, ``"latest-k"`` -> ``latest - k``, where ``latest`` is the latest
    (youngest) generation of the pedigree or population it is applied to."""
    v = canonical_base_generation(value)
    if not isinstance(v, str):
        return v
    m = _RELATIVE_BASE.match(v)
    return int(latest) - int(m.group(1) or 0)


_SEX_CODES = {"F": 0, "f": 0, 0: 0, "M": 1, "m": 1, 1: 1}
#: Schema tag of a hand-built pedigree spec (integration design, section 4.5).
PEDIGREE_SCHEMA = "psgs.pedigree/1"

_CASE = {1: "sink", -1: "source", 0: "terminal_mating"}


def _as_index(x: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.int64).ravel())
    return arr


def _pk():
    from . import _pedigree_kernels

    return _pedigree_kernels


def _csr(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR adjacency (indptr, indices) of edges ``src -> dst``; neighbors sorted per row."""
    src = np.ascontiguousarray(src, dtype=np.int64)
    dst = np.ascontiguousarray(dst, dtype=np.int64)
    return _pk().csr_counting_sort(src, dst, int(n))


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
#: Integer path-count sums whose terms could reach this bound are done in Python integers.
_INT_EXACT_LIMIT = 2.0 ** 62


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
    co_twin : (n,) int, optional
        Global index of each individual's co-twin, -1 for none (`mating.Twins`). A twin pair
        has the same parents and generation, and each names the other.
    twin_mz : (n,) int, optional
        1 for identical (monozygotic) twins, 0 fraternal, -1 not a twin. Required with
        ``co_twin``.

    Notes
    -----
    **Identical twins.** The relationships of the pedigree (paths, most recent common
    ancestors, `pair_types`) are structural: identical twins are a pair of full siblings born
    together, and a twin's child is the co-twin's nephew or niece. Kinship is genetic: identical
    twins have one genome, so every kinship computation (:meth:`kinship`,
    :meth:`kinship_matrix`, :meth:`inbreeding`, :meth:`kinship_within`,
    :meth:`kinship_matrix_within`) treats the second twin of a pair (the larger index) as the
    first: their kinship is ``(1 + F)/2``, as with oneself, and a twin's child has kinship 1/4
    with the co-twin, as with its parent. The coalescence paths of alleles
    (:meth:`coalescence_paths`, :meth:`coalescence_tally`, :meth:`coalescence_tally_pairs`) are
    genetic too: a second twin's alleles are its co-twin's. :attr:`mz_alias` maps each
    individual to the one whose genome it carries.

    A couple mated more than once (two union rows) is one mate edge, keeping its earliest
    round. Memory is O(n + u).
    """

    def __init__(self, mother, father, generation, sex=None, union=None, *,
                 mates=None, mate_round=None, labels=None, co_twin=None, twin_mz=None,
                 _mates_cover_parents: bool = False) -> None:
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
        self._validate_mates(mates, mate_round, both, _mates_cover_parents)

        if labels is not None:
            labels = tuple(str(x) for x in labels)
            if len(labels) != n:
                raise ValueError("labels must have one entry per individual.")
            if len(set(labels)) != n:
                raise ValueError("labels must be distinct.")
        self.labels = labels
        self._label_index = None if labels is None else {x: k for k, x in enumerate(labels)}
        self._set_twins(co_twin, twin_mz)
        self._memo_F: dict = {}       # base generation -> F per individual (see kinship)
        self._memo_S: dict = {}       # base generation -> path count between own alleles
        self._allele_graph = None

    # -- construction -------------------------------------------------------------------

    def _set_twins(self, co_twin, twin_mz) -> None:
        """Validate the twin columns and build the genetic graph (`mz_alias`, the parents of
        the kinship computations)."""
        n = self.n
        self.co_twin = self.twin_mz = None
        self.mz_alias = None
        self._kmother, self._kfather = self.mother, self.father
        if co_twin is None:
            if twin_mz is not None:
                raise ValueError("twin_mz requires co_twin.")
            return
        co = _as_index(co_twin, "co_twin")
        if twin_mz is None:
            raise ValueError("co_twin requires twin_mz.")
        mz = np.ascontiguousarray(np.asarray(twin_mz, dtype=np.int8).ravel())
        if co.size != n or mz.size != n:
            raise ValueError("co_twin and twin_mz must have one entry per individual.")
        has = np.flatnonzero(co >= 0)
        c = co[has]
        if np.any(c >= n) or np.any(c == has) or np.any(co[c] != has):
            raise ValueError("co_twin must pair individuals with each other (each naming the "
                             "other).")
        if (np.any(self.mother[c] != self.mother[has]) or np.any(self.father[c] != self.father[has])
                or np.any(self.generation[c] != self.generation[has])):
            raise ValueError("twins must have the same parents and generation.")
        if np.any(~np.isin(mz[has], (0, 1))) or np.any(mz[c] != mz[has]) or np.any(mz[co < 0] != -1):
            raise ValueError("twin_mz must be 0 or 1 for both twins of a pair and -1 otherwise.")
        if self.sex is not None and np.any((mz[has] == 1) & (self.sex[c] != self.sex[has])):
            raise ValueError("identical twins must have the same sex.")
        self.co_twin, self.twin_mz = co, mz
        second = has[(mz[has] == 1) & (c < has)]
        if not second.size:
            return
        alias = np.arange(n, dtype=np.int64)
        alias[second] = co[second]
        self.mz_alias = alias
        self._kmother = np.where(self.mother >= 0, alias[np.maximum(self.mother, 0)], -1)
        self._kfather = np.where(self.father >= 0, alias[np.maximum(self.father, 0)], -1)

    def _genetic(self, x) -> np.ndarray:
        """Indices with each identical twin mapped to the one whose genome it carries."""
        x = np.asarray(x, dtype=np.int64)
        return x if self.mz_alias is None else self.mz_alias[x]

    def mz_pairs(self, i, j) -> np.ndarray:
        """Bool per pair ``(i[k], j[k])``: are the two identical twins of each other?"""
        i, j = np.broadcast_arrays(np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64))
        if self.co_twin is None:
            return np.zeros(i.shape, dtype=bool)
        return (self.co_twin[i] == j) & (self.twin_mz[i] == 1)

    def _validate_mates(self, mates, mate_round, both: np.ndarray,
                        mates_cover_parents: bool) -> None:
        n = self.n
        if mates is None:
            if mate_round is not None:
                raise ValueError("mate_round requires mates.")
            self._raw_mates = None
            return
        m = np.asarray(mates, dtype=np.int64).reshape(-1, 2)
        if np.any((m < 0) | (m >= n)):
            raise ValueError(f"mates must hold global indices in [0, {n}).")
        if np.any(m[:, 0] == m[:, 1]):
            raise ValueError("an individual cannot mate with itself.")
        a = np.minimum(m[:, 0], m[:, 1])
        b = np.maximum(m[:, 0], m[:, 1])
        if mate_round is None:
            rnd = None
        else:
            rnd = np.ascontiguousarray(np.asarray(mate_round, dtype=np.int32).ravel())
            if rnd.size != a.size:
                raise ValueError("mate_round must have one entry per row of mates.")
            if np.any(rnd < 0):
                raise ValueError("mate_round must be non-negative.")
            if not mates_cover_parents and both.any():
                clo = np.minimum(self.mother[both], self.father[both])
                chi = np.maximum(self.mother[both], self.father[both])
                if not np.isin(clo * n + chi, a * n + b).all():
                    raise ValueError(
                        "mates must contain every parent couple when mate_round is given "
                        "(the round of a missing couple would be unknown)."
                    )
        self._raw_mates = (a, b, rnd)

    @cached_property
    def _off_csr(self) -> tuple[np.ndarray, np.ndarray]:
        mo, fa = self.mother, self.father
        m_ok, f_ok = mo >= 0, fa >= 0
        src = np.concatenate([mo[m_ok], fa[f_ok]])
        dst = np.concatenate([np.flatnonzero(m_ok), np.flatnonzero(f_ok)])
        return _csr(src, dst.astype(np.int64), self.n)

    @property
    def _off_indptr(self) -> np.ndarray:
        return self._off_csr[0]

    @property
    def _off_indices(self) -> np.ndarray:
        return self._off_csr[1]

    @cached_property
    def _couple(self) -> np.ndarray:
        mo, fa = self.mother, self.father
        both = (mo >= 0) & (fa >= 0)
        lo = np.minimum(mo, fa)
        hi = np.maximum(mo, fa)
        return np.where(both, lo * self.n + hi, -1).astype(np.int64)

    @cached_property
    def _mate_table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.n
        raw = self._raw_mates
        both = (self.mother >= 0) & (self.father >= 0)
        couple_lo = np.minimum(self.mother[both], self.father[both])
        couple_hi = np.maximum(self.mother[both], self.father[both])
        if raw is None:
            a, b = couple_lo, couple_hi
            rnd = np.zeros(a.size, dtype=np.int32)
        else:
            a, b, rnd = raw
            if rnd is None:
                rnd = np.zeros(a.size, dtype=np.int32)
                if couple_lo.size:
                    have = np.isin(couple_lo * n + couple_hi, a * n + b)
                    if not have.all():
                        a = np.concatenate([a, couple_lo[~have]])
                        b = np.concatenate([b, couple_hi[~have]])
                        rnd = np.concatenate([rnd, np.zeros((~have).sum(), dtype=np.int32)])
        key = a * n + b
        order = np.lexsort((rnd, key))
        key, rnd = key[order], rnd[order]
        first = np.ones(key.size, dtype=bool)
        first[1:] = key[1:] != key[:-1]
        key = np.ascontiguousarray(key[first])
        rnd = np.ascontiguousarray(rnd[first])
        edges = np.ascontiguousarray(np.column_stack([key // n, key % n]))
        self._raw_mates = None
        return edges, rnd, key

    @property
    def mate_edges(self) -> np.ndarray:
        return self._mate_table[0]

    @property
    def mate_round(self) -> np.ndarray:
        return self._mate_table[1]

    @property
    def _mate_key(self) -> np.ndarray:
        return self._mate_table[2]

    @cached_property
    def _mate_csr_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = self.mate_edges
        u = np.ascontiguousarray(e[:, 0], dtype=np.int64)
        v = np.ascontiguousarray(e[:, 1], dtype=np.int64)
        return _pk().csr_counting_sort_mates(u, v, self.n)

    @property
    def _mate_indptr(self) -> np.ndarray:
        return self._mate_csr_arrays[0]

    @property
    def _mate_nbr(self) -> np.ndarray:
        return self._mate_csr_arrays[1]

    @property
    def _mate_eid(self) -> np.ndarray:
        return self._mate_csr_arrays[2]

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
        mates_cover_parents = False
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
                both = (mother >= 0) & (father >= 0)
                mates_cover_parents = bool(np.all(has[both]))
        co_twin = twin_mz = None
        attrs = getattr(individuals, "attrs", None)
        if attrs is not None and "co_twin" in attrs:
            co_twin, twin_mz = attrs["co_twin"], attrs["twin_mz"]
        return cls(mother, father, individuals.generation,
                   sex=getattr(individuals, "sex", None), union=union,
                   mates=mates, mate_round=mate_round, co_twin=co_twin, twin_mz=twin_mz,
                   _mates_cover_parents=mates_cover_parents)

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
        a, b = int(a), int(b)
        if a == b or a < 0 or b < 0 or a >= self.n or b >= self.n:
            return np.zeros(0, dtype=np.int64)
        oa = self.offspring(a)
        ob = self.offspring(b)
        if oa.size == 0 or ob.size == 0:
            return np.zeros(0, dtype=np.int64)
        return np.intersect1d(oa, ob, assume_unique=True)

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

    def _walks_nodes(self, start: int, forced: int, max_mating: int) -> list:
        """Simple mating-graph walks from ``start`` (1..``max_mating`` edges), as
        ``(n_mu, end_node, prev_node, tail_frozenset)``."""
        indptr, nbr = self._mate_indptr, self._mate_nbr
        stack = [(start, forced)] if forced >= 0 else [(start,)]
        out = []
        while stack:
            nodes = stack.pop()
            n_mu = len(nodes) - 1
            if n_mu >= 1:
                out.append((n_mu, nodes[-1], nodes[-2], frozenset(nodes[1:])))
            if n_mu >= max_mating:
                continue
            v = nodes[-1]
            lo, hi = int(indptr[v]), int(indptr[v + 1])
            for idx in range(lo, hi):
                w = int(nbr[idx])
                if w not in nodes:
                    stack.append(nodes + (w,))
        return out

    def relate_labels(self, a, b, max_depth: int = 4, max_mating: int = 6) -> list[str]:
        """Parameter-free relationship label ``relate(a[k], b[k]).label_name`` for each pair,
        computed in batch by caching per-individual lineal ends and mating walks."""
        a_arr, b_arr = self._pair_args(a, b)
        k = a_arr.size
        if k == 0:
            return []
        a_list = a_arr.tolist()
        b_list = b_arr.tolist()
        ends_cache: dict[int, list] = {}
        lineal_cache: dict[int, dict[int, int]] = {}
        attach_cache: dict[int, dict[int, list]] = {}
        walk_cache: dict[tuple[int, int], list] = {}
        reach_cache: dict[int, dict[int, list]] = {}
        sig_cache: dict[tuple, tuple[tuple, str]] = {}

        def sig_info(spec: tuple) -> tuple[tuple, str]:
            hit = sig_cache.get(spec)
            if hit is None:
                ps = PathSignature(*spec)
                hit = (ps.label_key, signature_name(ps))
                sig_cache[spec] = hit
            return hit

        def get_ends(u: int) -> list:
            res = ends_cache.get(u)
            if res is None:
                res = self._ends(u, max_depth)
                ends_cache[u] = res
            return res

        def get_lineal(u: int) -> dict[int, int]:
            res = lineal_cache.get(u)
            if res is None:
                res = {}
                for nodes, steps, _ in get_ends(u):
                    if steps != 0:
                        v = nodes[-1]
                        prev = res.get(v)
                        if prev is None or abs(steps) < abs(prev):
                            res[v] = steps
                lineal_cache[u] = res
            return res

        def get_attach(u: int) -> dict[int, list]:
            res = attach_cache.get(u)
            if res is None:
                res = {}
                for nodes, steps, forced in get_ends(u):
                    abs_s = abs(steps)
                    case_b = ("terminal_mating" if steps == 0
                              else ("sink" if steps > 0 else "source"))
                    res.setdefault(nodes[-1], []).append(
                        (frozenset(nodes[:-1]), frozenset(nodes), steps, abs_s, forced, case_b)
                    )
                attach_cache[u] = res
            return res

        def get_walks(start: int, forced: int) -> list:
            ck = (start, forced)
            res = walk_cache.get(ck)
            if res is None:
                res = self._walks_nodes(start, forced, max_mating)
                walk_cache[ck] = res
            return res

        def get_reach(u: int) -> dict[int, list]:
            res = reach_cache.get(u)
            if res is None:
                res = {}
                for nodes_a, steps_a, forced_a in get_ends(u):
                    if steps_a > 0 and forced_a < 0:
                        continue
                    na_set = frozenset(nodes_a)
                    out_start = steps_a > 0
                    abs_sa = abs(steps_a)
                    case_a = ("terminal_mating" if steps_a == 0
                              else ("sink" if steps_a > 0 else "source"))
                    for n_mu, end_node, prev_node, ch_tail in get_walks(nodes_a[-1], forced_a):
                        if na_set.intersection(ch_tail):
                            continue
                        res.setdefault(end_node, []).append(
                            (abs_sa + n_mu, abs_sa, n_mu, out_start, case_a, prev_node,
                             na_set, na_set | ch_tail)
                        )
                reach_cache[u] = res
            return res

        self_name = sig_info((0, 0, (), "sink", "sink"))[1]
        out: list[str] = []
        for ai, bi in zip(a_list, b_list):
            if ai == bi:
                out.append(self_name)
                continue
            best_key = None
            best_name = "unrelated"
            best_steps = 1 << 30
            lin = get_lineal(ai).get(bi)
            if lin is not None:
                ca, cb = ("sink", "source") if lin > 0 else ("source", "sink")
                best_key, best_name = sig_info((abs(lin), 0, (), ca, cb))
                best_steps = abs(lin)
            ra = get_reach(ai)
            ab = get_attach(bi)
            if ra and ab:
                common = (ra.keys() & ab.keys()) if len(ra) <= len(ab) else (ab.keys() & ra.keys())
                for end_node in common:
                    b_entries = ab[end_node]
                    for (a_mu, abs_sa, n_mu, out_start, case_a, prev_node,
                         na_set, u_set) in ra[end_node]:
                        if a_mu > best_steps or bi in na_set:
                            continue
                        for tail_set, nb_set, steps_b, abs_sb, forced_b, case_b in b_entries:
                            tot = a_mu + abs_sb
                            if tot > best_steps:
                                continue
                            if ai in nb_set:
                                continue
                            if steps_b > 0 and prev_node != forced_b:
                                continue
                            n_o = int(out_start) + int(steps_b > 0)
                            if n_mu == 1 and n_o == 1:
                                continue
                            if u_set.intersection(tail_set):
                                continue
                            lk, nm = sig_info(
                                (abs_sa + abs_sb, n_o, ((n_mu, n_o),), case_a, case_b)
                            )
                            if best_key is None or lk < best_key:
                                best_key, best_name, best_steps = lk, nm, tot
            out.append(best_name)
        return out

    # -- pairwise distances ---------------------------------------------------------------

    def _mate_adjacency(self):
        if not hasattr(self, "_mate_csr"):
            import scipy.sparse as sp

            indptr, nbr = self._mate_indptr, self._mate_nbr
            data = np.ones(nbr.size, dtype=np.int8)
            self._mate_csr = sp.csr_matrix((data, nbr, indptr), shape=(self.n, self.n))
        return self._mate_csr

    def mating_tree(self) -> np.ndarray:
        """Component of the mating graph each individual belongs to (its tree, under the
        writeup's ``No-mating-loops``); an individual with no mate is alone in its own."""
        if not hasattr(self, "_mate_comp"):
            if self.n < (1 << 31):
                e = self.mate_edges
                u = np.ascontiguousarray(e[:, 0], dtype=np.int64)
                v = np.ascontiguousarray(e[:, 1], dtype=np.int64)
                self._mate_comp = _pk().connected_components_uf(u, v, self.n)
            else:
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
        a = np.ascontiguousarray(a.ravel(), dtype=np.int64)
        b = np.ascontiguousarray(b.ravel(), dtype=np.int64)
        out = np.empty(a.size, dtype=np.float64)
        if a.size:
            comp = self.mating_tree()
            _pk().mating_distance_bfs(self._mate_indptr, self._mate_nbr, comp, a, b, out)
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

    # -- ancestry sweeps ------------------------------------------------------------------------
    #
    # Every pairwise ancestry quantity below (kinship, MRCAs, the Max-MRCAs and Unrelated-mates
    # checks, coalescence-path counts) is computed from per-node ancestries ("rows"): the
    # ancestors-or-self of a node back to the base generation, each with the number of routes
    # to it, or the sum of ``z^steps`` over them. A row holds at most ``min(2^d, N_t)``
    # ancestors at depth ``d`` (``N_t`` the size of that generation), so it is ``2^(G+1)`` for a
    # shallow pedigree and linear in ``G`` once the ancestry covers whole generations; pairs
    # are never expanded into ancestor pairs (``4^G``). Pairs are processed in chunks sized by
    # ``sweep_budget``, and the only state kept between calls is one value per individual (the
    # inbreeding coefficients and path counts the recursions need), per base generation.

    #: Approximate number of (row, ancestor) entries one chunk of pairs may hold; the peak
    #: memory of a chunk is about 100 bytes per entry.
    sweep_budget = 4_000_000

    def _graph(self, allele: bool, genetic: bool = False):
        """``(generation, parent_1, parent_2)`` per node of the individual or the allele graph.

        Allele ``2 x + s`` is ``x``'s maternal (``s = 0``) or paternal (``s = 1``) allele; its
        parents are the two alleles of ``x``'s mother, or of its father. ``genetic`` (individual
        graph only): parents through `mz_alias` (the graph of the kinship computations).
        """
        if not allele:
            if genetic:
                return self.generation, self._kmother, self._kfather
            return self.generation, self.mother, self.father
        if self._allele_graph is None:
            # alleles are genetic: a second identical twin's alleles come through its co-twin
            par = np.empty(2 * self.n, dtype=np.int64)
            par[0::2] = self._kmother
            par[1::2] = self._kfather
            self._allele_graph = (np.repeat(self.generation, 2),
                                  np.where(par >= 0, 2 * par, -1),
                                  np.where(par >= 0, 2 * par + 1, -1))
        return self._allele_graph

    def _sweep(self, tags, nodes, base: int, *, allele: bool = False, weights=(), stop=None,
               genetic: bool = False):
        """Every ancestor-or-self of each ``(tag, node)``, back to the base generation.

        Nodes are expanded one generation at a time, most recent first, so each ancestor is
        reached by all of its routes before it is expanded: every ``(tag, ancestor)`` appears
        once, with its weights summed over routes. A node at or before ``base`` is not
        expanded (a founder), nor is a parent that is unknown.

        Parameters
        ----------
        weights : sequence of (z, dtype)
            For each, the weight of an ancestor is the sum over routes of ``z^steps``.
        stop : callable, optional
            ``stop(g, tag, node)``, called with the (unique) entries of each generation ``g``
            once they are complete; returns the tags whose ancestries need not go further
            (or None).

        Returns
        -------
        tag, node, list of weight arrays
            Unique ``(tag, node)``, in no particular order.
        """
        gen, p1, p2 = self._graph(allele, genetic)
        m = gen.size
        t = np.asarray(tags, dtype=np.int64).ravel()
        x = np.asarray(nodes, dtype=np.int64).ravel()
        ws = [np.ones(t.size, dtype=dt) for _, dt in weights]
        out_t, out_x, out_w = [], [], [[] for _ in weights]
        while t.size:
            gx = gen[x]
            g = int(gx.max())
            act = gx == g
            at, ax, aw = t[act], x[act], [w[act] for w in ws]
            rest = ~act
            t, x, ws = t[rest], x[rest], [w[rest] for w in ws]
            key = at * m + ax
            order = np.argsort(key, kind="stable")
            key = key[order]
            first = np.empty(key.size, dtype=bool)
            first[0] = True
            np.not_equal(key[1:], key[:-1], out=first[1:])
            starts = np.flatnonzero(first)
            at, ax = at[order][starts], ax[order][starts]
            aw = [np.add.reduceat(w[order], starts) for w in aw]
            out_t.append(at)
            out_x.append(ax)
            for lst, w in zip(out_w, aw):
                lst.append(w)
            if stop is not None:
                done = stop(g, at, ax)
                if done is not None and len(done):
                    done = np.asarray(done, dtype=np.int64)
                    keep = ~np.isin(at, done)
                    at, ax, aw = at[keep], ax[keep], [w[keep] for w in aw]
                    keep = ~np.isin(t, done)
                    t, x, ws = t[keep], x[keep], [w[keep] for w in ws]
            if g <= base or not at.size:
                continue
            nt, nx, nw = [t], [x], [[w] for w in ws]
            for par in (p1, p2):
                pa = par[ax]
                ok = pa >= 0
                nt.append(at[ok])
                nx.append(pa[ok])
                for lst, w, (z, _) in zip(nw, aw, weights):
                    lst.append(w[ok] if z == 1 else w[ok] * z)
            t, x = np.concatenate(nt), np.concatenate(nx)
            ws = [np.concatenate(lst) for lst in nw]
        if not out_t:
            return (np.zeros(0, np.int64), np.zeros(0, np.int64),
                    [np.zeros(0, dt) for _, dt in weights])
        return (np.concatenate(out_t), np.concatenate(out_x),
                [np.concatenate(lst) for lst in out_w])

    def _row_cost(self, nodes, base: int, allele: bool = False) -> np.ndarray:
        """Upper bound on the size of each node's row (``2^(depth+1)``, capped by the graph)."""
        gen = self._graph(allele)[0]
        floor = max(base, int(self.generation.min()) if self.n else 0)
        depth = np.clip(gen[nodes].astype(np.int64) - floor, 0, 40)
        return np.minimum(2.0 ** (depth + 1), float(gen.size))

    def _chunks(self, cost: np.ndarray):
        """Consecutive ``(start, stop)`` slices whose summed cost stays within the budget (a
        single item over the budget gets a slice of its own)."""
        cum = np.cumsum(cost)
        start, k = 0, cost.size
        while start < k:
            done = cum[start - 1] if start else 0.0
            stop = max(int(np.searchsorted(cum, done + self.sweep_budget, side="right")),
                       start + 1)
            yield start, stop
            start = stop

    def _pair_chunks(self, a, b, base: int, allele: bool = False):
        """Chunks of pairs for row-based evaluation: ``(index, inverse, members)`` per chunk,
        with ``index`` the pairs of the chunk, ``members`` their distinct members and
        ``inverse`` the position in ``members`` of each pair's ``a`` then ``b``.

        Pairs are taken in order of their members so that pairs sharing a member tend to share
        a chunk (and its row); a pair is costed by its larger member's row, the smaller being
        copied once per pair and the larger shared with neighboring pairs.
        """
        order = np.lexsort((np.maximum(a, b), np.minimum(a, b)))
        ca, cb = self._row_cost(a[order], base, allele), self._row_cost(b[order], base, allele)
        for s, e in self._chunks(np.maximum(ca, cb)):
            idx = order[s:e]
            members, inv = np.unique(np.concatenate([a[idx], b[idx]]), return_inverse=True)
            yield idx, inv, members

    def _rows(self, nodes, base: int, *, allele: bool = False, weights=(), genetic: bool = False):
        """CSR rows ``(indptr, ancestor, [weights])`` of ``nodes``, ancestors sorted per row."""
        nodes = np.asarray(nodes, dtype=np.int64)
        m = self._graph(allele)[0].size
        t, x, ws = self._sweep(np.arange(nodes.size), nodes, base, allele=allele,
                               weights=weights, genetic=genetic)
        order = np.argsort(t * m + x, kind="stable")
        t, x, ws = t[order], x[order], [w[order] for w in ws]
        indptr = np.zeros(nodes.size + 1, dtype=np.int64)
        np.cumsum(np.bincount(t, minlength=nodes.size), out=indptr[1:])
        return indptr, x, ws

    @staticmethod
    def _row_entries(indptr, rows):
        """For each ``rows[j]``, the positions of its CSR entries: ``(j, position)``."""
        starts = indptr[rows]
        counts = indptr[rows + 1] - starts
        j = np.repeat(np.arange(rows.size, dtype=np.int64), counts)
        offs = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts,
                                                                         counts)
        return j, np.repeat(starts, counts) + offs

    @staticmethod
    def _row_keys(indptr, anc, m: int) -> np.ndarray:
        """Sorted keys ``row * m + ancestor`` of CSR rows."""
        return np.repeat(np.arange(indptr.size - 1, dtype=np.int64), np.diff(indptr)) * m + anc

    def _common(self, rows, ia, ib, m: int):
        """Common ancestors of each pair of rows ``(ia[j], ib[j])``.

        The smaller row of each pair is listed and looked up in the other (by its sorted keys),
        so only one row per pair is copied. Returns ``(j, pos_small, pos_big)``: the pair and
        the positions of the common ancestor in the two rows, sorted by pair then ancestor.
        """
        indptr, anc, keys = rows
        size = np.diff(indptr)
        swap = size[ib] > size[ia]
        small = np.where(swap, ia, ib)
        big = np.where(swap, ib, ia)
        j, ps = self._row_entries(indptr, small)
        if not j.size:
            return j, ps, ps
        q = big[j] * m + anc[ps]
        pos = np.searchsorted(keys, q)
        pos[pos == keys.size] = 0
        hit = np.flatnonzero(keys[pos] == q)
        return j[hit], ps[hit], pos[hit]

    def _pair_dot(self, rows, ia, ib, terms, *, allele: bool = False) -> list:
        """``sum_s w(a, s) w(b, s) r(s)`` over the common ancestors ``s`` of each pair of rows.

        ``rows`` is ``(indptr, ancestor, keys)``; ``terms`` is a list of ``(w, resid,
        exact_int)``, with ``w`` the weights of the row entries and ``resid`` mapping ancestors
        to ``r``. With ``exact_int`` the weights and ``r`` are integers and the sum is exact (in
        Python integers when int64 could overflow). Returns one array per term.
        """
        m = self._graph(allele)[0].size
        k = ia.size
        j, pa, pb = self._common(rows, ia, ib, m)
        outs = []
        if j.size:
            node = rows[1][pa]
            first = np.empty(j.size, dtype=bool)
            first[0] = True
            np.not_equal(j[1:], j[:-1], out=first[1:])
            starts = np.flatnonzero(first)
        for w, resid, exact_int in terms:
            out = np.zeros(k, dtype=np.int64 if exact_int else np.float64)
            if j.size:
                wa, wb, r = w[pa], w[pb], resid(node)
                if exact_int:
                    per_pair = np.diff(np.append(starts, j.size)).max()
                    bound = (float(np.abs(wa).max()) * float(np.abs(wb).max())
                             * float(np.abs(r).max()) * float(per_pair))
                    if bound >= _INT_EXACT_LIMIT:
                        out = out.astype(object)
                        wa, wb, r = wa.astype(object), wb.astype(object), r.astype(object)
                out[j[starts]] = np.add.reduceat(wa * wb * r, starts)
            outs.append(out)
        return outs

    def _inbreedable(self, base: int) -> np.ndarray:
        """Individuals after the base generation with both parents known."""
        return (self.generation > base) & (self._kmother >= 0) & (self._kfather >= 0)

    def _strict_ancestors(self, members, base: int) -> np.ndarray:
        """Every parent of an ancestor-or-self of ``members`` within the window, sorted."""
        _, anc, _ = self._sweep(np.zeros(len(members), dtype=np.int64), members, base,
                                genetic=True)
        anc = anc[self.generation[anc] > base]
        par = np.concatenate([self._kmother[anc], self._kfather[anc]])
        return np.unique(par[par >= 0])

    def _inbreeding_memo(self, base: int) -> np.ndarray:
        """Per individual, ``F`` relative to ``base`` (0 when not inbreedable; NaN until
        computed)."""
        if base not in self._memo_F:
            self._memo_F[base] = np.where(self._inbreedable(base), np.nan, 0.0)
        return self._memo_F[base]

    @cached_property
    def _gen_buckets(self) -> tuple[np.ndarray, int]:
        if self.n == 0:
            return np.zeros(0, dtype=np.int64), 0
        gmin = int(self.generation.min())
        gmax = int(self.generation.max())
        if gmax - gmin <= 4096:
            return np.ascontiguousarray(self.generation.astype(np.int64) - gmin), gmax - gmin + 1
        ug, inv = np.unique(self.generation, return_inverse=True)
        return np.ascontiguousarray(inv.reshape(-1), dtype=np.int64), int(ug.size)

    def _ensure_inbreeding_targets(self, starts: np.ndarray, base: int) -> np.ndarray:
        """Compute ``F`` (relative to ``base``) for ``starts`` and all their ancestors via
        compiled generation-bucketed Meuwissen-Luo decomposition."""
        F = self._inbreeding_memo(base)
        if starts.size == 0 or self.n == 0:
            return F
        gb, nb = self._gen_buckets
        pk = _pk()
        ordered = pk.collect_inbreeding_need(
            np.ascontiguousarray(starts, dtype=np.int64),
            self._kmother, self._kfather, self.generation, gb, nb, int(base), F,
        )
        if ordered.size:
            pk.compute_inbreeding_ml(
                ordered, self._kmother, self._kfather, self.generation, gb, nb, int(base), F,
            )
        return F

    def _ensure_inbreeding(self, members, base: int) -> np.ndarray:
        """Compute ``F`` (relative to ``base``) of every strict ancestor of ``members``, oldest
        generation first, so that each kinship of parents finds the ``F`` it needs."""
        m = np.asarray(members, dtype=np.int64).ravel()
        if m.size == 0:
            return self._inbreeding_memo(base)
        live = m[self.generation[m] > base]
        if live.size == 0:
            return self._inbreeding_memo(base)
        par = np.concatenate([self._kmother[live], self._kfather[live]])
        par = par[par >= 0]
        return self._ensure_inbreeding_targets(par, base)

    def _ind_resid(self, base: int):
        """``r(x) = D_x / 2``, with ``D_x`` the Mendelian-sampling variance: ``1/2`` for a founder,
        else ``1/2 - sum over known parents (1 + F_parent) / 8``."""
        F, gen, mo, fa = self._inbreeding_memo(base), self.generation, self._kmother, self._kfather

        def resid(x):
            out = np.full(x.size, 0.5)
            inner = gen[x] > base
            for par in (mo, fa):
                p = par[x]
                ok = inner & (p >= 0)
                out[ok] -= 0.125 * (1.0 + F[p[ok]])
            return out
        return resid

    def _kinship_pairs(self, a, b, base: int) -> np.ndarray:
        """Kinship ``phi(a_k, b_k) = sum_s T_as T_bs D_s / 2`` (Henderson's ``2 Phi = T D T'``,
        ``T`` the expected genome fractions inherited from each ancestor), assuming ``F`` is
        known for every strict ancestor of the pairs."""
        a = np.asarray(a, dtype=np.int64)
        b = np.asarray(b, dtype=np.int64)
        out = np.zeros(a.size, dtype=np.float64)
        resid = self._ind_resid(base)
        for idx, inv, members in self._pair_chunks(a, b, base):
            indptr, anc, (w,) = self._rows(members, base, weights=((0.5, np.float64),),
                                           genetic=True)
            rows = (indptr, anc, self._row_keys(indptr, anc, self.n))
            k = idx.size
            out[idx] = self._pair_dot(rows, inv[:k], inv[k:], [(w, resid, False)])[0]
        return out

    # -- most recent common ancestors -------------------------------------------------------

    def ancestors_or_self(self, i: int, base_generation: int | None = None) -> frozenset:
        """``i`` and every ancestor of ``i`` back to the base generation (an individual at or
        before ``base_generation`` is a founder: its own ancestors are not followed)."""
        _, anc, _ = self._sweep([0], [int(i)], self._base(base_generation))
        return frozenset(int(x) for x in anc)

    def common_ancestors(self, a: int, b: int, base_generation: int | None = None) -> frozenset:
        """Recent common ancestors of ``a`` and ``b``, counting each as its own ancestor (so a
        lineal ancestor of the other is one, and ``a`` is one of ``(a, a)``)."""
        return (self.ancestors_or_self(a, base_generation)
                & self.ancestors_or_self(b, base_generation))

    def _pair_args(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        return a.ravel(), b.ravel()

    def _mrca_sweep(self, a, b, base: int, window: bool = False):
        """MRCAs of each pair by a joint sweep of both ancestries that stops, per pair, at the
        first generation holding a common ancestor (so its cost is the pair's recent ancestry
        only, unless the pair is unrelated).

        Returns ``(n_mrca, t_hat, (pair, mrca), (pair, node))``: counts, generations (``-inf``
        when unrelated), the MRCAs, and with ``window`` every ancestor-or-self of either member
        reached (for a related pair: those at or after ``t_hat``).
        """
        m = self.n
        k = a.size
        n_mrca = np.zeros(k, dtype=np.int64)
        t_hat = np.full(k, -np.inf)
        hit_j, hit_x, win_j, win_x = [], [], [], []
        cost = self._row_cost(a, base) + self._row_cost(b, base)
        for s, e in self._chunks(cost):
            kk = e - s
            j = np.arange(kk, dtype=np.int64)

            def stop(g, t, x, s=s):
                side0 = (t & 1) == 0
                k0 = (t[side0] >> 1) * m + x[side0]
                k1 = (t[~side0] >> 1) * m + x[~side0]
                common = np.intersect1d(k0, k1, assume_unique=True)
                if not common.size:
                    return None
                jj, xx = common // m, common % m
                hit_j.append(s + jj)
                hit_x.append(xx)
                done = np.unique(jj)
                n_mrca[s + done] = np.bincount(jj)[done]
                t_hat[s + done] = g
                return np.concatenate([2 * done, 2 * done + 1])

            t, x, _ = self._sweep(np.concatenate([2 * j, 2 * j + 1]),
                                  np.concatenate([a[s:e], b[s:e]]), base, stop=stop)
            if window:
                win_j.append(s + (t >> 1))
                win_x.append(x)
        cat = lambda lst: np.concatenate(lst) if lst else np.zeros(0, np.int64)  # noqa: E731
        return n_mrca, t_hat, (cat(hit_j), cat(hit_x)), (cat(win_j), cat(win_x))

    def mrca_pairs(self, a, b, base_generation: int | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
        """Number of MRCAs and their generation ``t_hat`` for each pair ``(a[k], b[k])``
        (``t_hat = -inf`` for an unrelated pair); see :meth:`mrca`."""
        a, b = self._pair_args(a, b)
        n_mrca, t_hat, _, _ = self._mrca_sweep(a, b, self._base(base_generation))
        return n_mrca, t_hat

    def mrca_sets(self, a, b, base_generation: int | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The MRCAs of every pair ``(a[k], b[k])``, as flat arrays.

        Returns ``(n_mrca, t_hat, pair, mrca)``: per pair the number of MRCAs and their
        generation (``-inf`` when unrelated back to ``base_generation``), and one row per
        (pair, MRCA), sorted by pair then MRCA. A lineal pair's MRCA is its ancestor member.
        """
        a, b = self._pair_args(a, b)
        n_mrca, t_hat, (pj, mx), _ = self._mrca_sweep(a, b, self._base(base_generation))
        order = np.lexsort((mx, pj))
        return n_mrca, t_hat, pj[order], mx[order]

    def mrca(self, a: int, b: int, base_generation: int | None = None
             ) -> tuple[int | None, tuple[int, ...]]:
        """Most recent common ancestors of a pair: ``(t_hat, MRCAs)``.

        ``t_hat`` (the writeup's ``\\hat t_{ij}``) is the most recent generation holding a
        recent common ancestor; the MRCAs (``\\widehat{\\mathcal{A}}_{ij}``) are the common
        ancestors of that generation, sorted. ``{b}`` when ``b`` is an ancestor of ``a``,
        ``{a}`` for ``a == b``; ``(None, ())`` for an unrelated pair.
        """
        _, t_hat, (_, mx), _ = self._mrca_sweep(np.array([int(a)]), np.array([int(b)]),
                                                self._base(base_generation))
        if t_hat[0] == -np.inf:
            return None, ()
        return int(t_hat[0]), tuple(sorted(int(x) for x in mx))

    def max_mrcas_pairs(self, a, b, base_generation: int | None = None) -> dict:
        """The ``Max-MRCAs`` clauses for each pair ``(a[k], b[k])``, as arrays: ``n_mrca``,
        ``more_than_two``, ``no_shared_child``, ``stray_ancestor``, ``violated`` (see
        :meth:`max_mrcas`).

        Clause 3 needs every common ancestor back to the base generation, so each member's
        whole ancestry is traced (once per individual per chunk, shared by its pairs).
        """
        a, b = self._pair_args(a, b)
        base = self._base(base_generation)
        m, gen = self.n, self.generation
        k = a.size
        out = {key: np.zeros(k, dtype=bool)
               for key in ("more_than_two", "no_shared_child", "stray_ancestor")}
        n_mrca = np.zeros(k, dtype=np.int64)
        for idx, inv, members in self._pair_chunks(a, b, base):
            kk = idx.size
            indptr, anc, _ = self._rows(members, base)
            rows = (indptr, anc, self._row_keys(indptr, anc, m))
            ia, ib = inv[:kk], inv[kk:]
            cj, cpos, _ = self._common(rows, ia, ib, m)
            cx = anc[cpos]                                # common ancestors, by pair then index
            if not cj.size:
                continue
            first = np.empty(cj.size, dtype=bool)
            first[0] = True
            np.not_equal(cj[1:], cj[:-1], out=first[1:])
            starts = np.flatnonzero(first)
            t_max = np.full(kk, -1, dtype=np.int64)
            t_max[cj[starts]] = np.maximum.reduceat(gen[cx].astype(np.int64), starts)
            is_m = gen[cx] == t_max[cj]
            mj, mx = cj[is_m], cx[is_m]                   # MRCAs, sorted by pair then index
            n = np.bincount(mj, minlength=kk)
            n_mrca[idx] = n
            out["more_than_two"][idx] = n > 2
            # clause 2: two MRCAs, and each member has an ancestor-or-self child of both
            two = np.flatnonzero(n == 2)
            if two.size:
                sel = np.isin(mj, two)
                pairs2 = mx[sel].reshape(-1, 2)
                couple = pairs2[:, 0] * m + pairs2[:, 1]
                has = np.ones(two.size, dtype=bool)
                for side in (ia, ib):
                    jj, pp = self._row_entries(indptr, side[two])
                    hit = self._couple[anc[pp]] == couple[jj]
                    has &= np.bincount(jj[hit], minlength=two.size) > 0
                out["no_shared_child"][idx[two]] = ~has
            # clause 3: a common ancestor that is not an ancestor-or-self of an MRCA
            umx, minv = np.unique(mx, return_inverse=True)
            mptr, manc, _ = self._rows(umx, base)
            mkeys = self._row_keys(mptr, manc, m)
            mstart = np.zeros(kk + 1, dtype=np.int64)
            np.cumsum(n, out=mstart[1:])
            reps = n[cj]
            e_idx = np.repeat(np.arange(cj.size, dtype=np.int64), reps)
            offs = np.arange(e_idx.size, dtype=np.int64) - np.repeat(np.cumsum(reps) - reps, reps)
            q = minv[mstart[cj[e_idx]] + offs] * m + cx[e_idx]
            pos = np.searchsorted(mkeys, q)
            pos[pos == mkeys.size] = 0
            found = mkeys[pos] == q
            covered = np.bincount(e_idx[found], minlength=cj.size) > 0
            out["stray_ancestor"][idx[cj[~covered]]] = True
        out["violated"] = out["more_than_two"] | out["no_shared_child"] | out["stray_ancestor"]
        out["n_mrca"] = n_mrca
        return out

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
        out = self.max_mrcas_pairs(int(a), int(b), base_generation)
        res = {key: bool(v[0]) for key, v in out.items() if key != "n_mrca"}
        return {"n_mrca": int(out["n_mrca"][0]), **res}

    def unrelated_mates_pairs(self, a, b, base_generation: int | None = None) -> dict:
        """The ``Unrelated-mates`` check for each pair ``(a[k], b[k])``, as arrays:
        ``n_couples``, ``n_related``, ``violated`` (see :meth:`unrelated_mates`).

        The window of a pair is its ancestry from the MRCAs down, so it is traced only that
        far; each distinct couple of the windows is then tested once, by a sweep that stops at
        the couple's first common ancestor.
        """
        a, b = self._pair_args(a, b)
        base = self._base(base_generation)
        k = a.size
        _, t_hat, _, (wj, wx) = self._mrca_sweep(a, b, base, window=True)
        gen = self.generation
        keep = ((t_hat[wj] > -np.inf) & (gen[wx] >= t_hat[wj]) & (gen[wx] > base)
                & (self._couple[wx] >= 0))
        pc = np.unique(np.column_stack([wj[keep], self._couple[wx[keep]]]), axis=0)
        pj, pck = pc[:, 0], pc[:, 1]                      # distinct (pair, couple)
        couples, cinv = np.unique(pck, return_inverse=True)
        _, ct, _, _ = self._mrca_sweep(couples // self.n, couples % self.n, base)
        related = (ct > -np.inf)[cinv]
        n_couples = np.bincount(pj, minlength=k)
        n_related = np.bincount(pj[related], minlength=k)
        return {"n_couples": n_couples, "n_related": n_related, "violated": n_related > 0}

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
        out = self.unrelated_mates_pairs(int(a), int(b), base_generation)
        return {"n_couples": int(out["n_couples"][0]), "n_related": int(out["n_related"][0]),
                "violated": bool(out["violated"][0])}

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
        gen, mo, fa = self.generation, self._kmother, self._kfather
        out: dict = {}
        stack = [((int(self._genetic(i)), side),)]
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
        a, b = int(self._genetic(a)), int(self._genetic(b))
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

    def _path_count_memo(self, base: int) -> np.ndarray:
        """Per individual, the number of possible coalescence paths between its two alleles
        relative to ``base`` (0 when not inbreedable; -1 until computed)."""
        if base not in self._memo_S:
            self._memo_S[base] = np.where(self._inbreedable(base), -1, 0).astype(np.int64)
        return self._memo_S[base]

    def _ensure_path_counts(self, members, base: int) -> np.ndarray:
        """Path counts between the two alleles of every strict ancestor of ``members``, oldest
        generation first (as :meth:`_ensure_inbreeding`)."""
        S = self._path_count_memo(base)
        par = self._strict_ancestors(members, base)
        need = par[S[par] < 0]
        gens = self.generation[need]
        for g in np.unique(gens):
            grp = need[gens == g]
            counts, _ = self._allele_pair_sums(2 * grp, 2 * grp + 1, base, half=False)
            if counts.size and int(counts.max()) >= 2 ** 62:
                raise OverflowError("more than 2^62 possible coalescence paths between the two "
                                    "alleles of an ancestor; pass a more recent base_generation")
            S[grp] = counts.astype(np.int64)
        return S

    def _allele_resid(self, base: int, count: bool):
        """``r`` per allele of the allele-level ``Theta_z = A D A'``: 1 for a founder allele;
        otherwise ``1 - 2 z^2 (1 + Theta_z(parent's two alleles))``, which is ``(1 - F_p) / 2``
        for ``z = 1/2`` (weights) and ``-1 - 2 S_p`` for ``z = 1`` (path counts)."""
        gen = self.generation
        par_of = np.empty(2 * self.n, dtype=np.int64)
        par_of[0::2] = self._kmother          # genetic parents, as the F and S memos use
        par_of[1::2] = self._kfather
        memo = self._path_count_memo(base) if count else self._inbreeding_memo(base)

        def resid(al):
            p = par_of[al]
            inner = (gen[al >> 1] > base) & (p >= 0)
            if count:
                out = np.ones(al.size, dtype=np.int64)
                out[inner] = -1 - 2 * memo[p[inner]]
            else:
                out = np.ones(al.size, dtype=np.float64)
                out[inner] = 0.5 * (1.0 - memo[p[inner]])
            return out
        return resid

    def _allele_pair_sums(self, alpha, beta, base: int, *, half: bool = True,
                          count: bool = True):
        """For allele pairs ``(alpha[k], beta[k])``: the number of possible coalescence paths
        between them and the sum of ``2^-|C|`` over those paths (each None when not asked).

        Both are ``Theta_z(alpha, beta) = sum_s A_z(alpha, s) A_z(beta, s) r_z(s)``, with
        ``A_z(alpha, s)`` the sum of ``z^steps`` over the transmission chains from allele ``s``
        down to ``alpha``; ``z = 1`` counts the paths and ``z = 1/2`` weighs them. This is the
        recursion of ``eq:possible-cpaths`` (expand the later allele into its two parent alleles;
        one zero-length path from an allele to itself) solved by triangular factorization, as
        Henderson's ``T D T'`` solves the kinship recursion. Assumes the per-individual
        ``F`` and path counts of every strict ancestor are known.
        """
        alpha = np.asarray(alpha, dtype=np.int64)
        beta = np.asarray(beta, dtype=np.int64)
        k = alpha.size
        counts = np.zeros(k, dtype=np.int64) if count else None
        weights = np.zeros(k, dtype=np.float64) if half else None
        spec = []
        if count:
            spec.append((1, np.int64))
        if half:
            spec.append((0.5, np.float64))
        r_count = self._allele_resid(base, True) if count else None
        r_half = self._allele_resid(base, False) if half else None
        for idx, inv, members in self._pair_chunks(alpha, beta, base, allele=True):
            kk = idx.size
            indptr, anc, ws = self._rows(members, base, allele=True, weights=spec)
            rows = (indptr, anc, self._row_keys(indptr, anc, 2 * self.n))
            terms = []
            if count:
                terms.append((ws[0], r_count, True))
            if half:
                terms.append((ws[-1], r_half, False))
            res = self._pair_dot(rows, inv[:kk], inv[kk:], terms, allele=True)
            if count:
                c = res[0]
                if c.dtype == object and counts.dtype != object:
                    counts = counts.astype(object)
                counts[idx] = c
            if half:
                weights[idx] = res[-1]
        return counts, weights

    def coalescence_tally_pairs(self, a, b, base_generation: int | None = None) -> np.ndarray:
        """Per pair ``(a[k], b[k])`` and side pair ``(u, v)`` in ``(mm, mp, pm, pp)`` order, the
        number of possible coalescence paths and the sum of ``2^-|C|`` over them
        (``\\widehat\\Theta^{(uv)}_{ab}``): a ``(k, 4, 2)`` float64 array.

        Computed without listing the paths (see :meth:`_allele_pair_sums`): the cost is that of
        the two members' allele ancestries, not of the number of paths.
        """
        a, b = self._pair_args(a, b)
        a, b = self._genetic(a), self._genetic(b)
        base = self._base(base_generation)
        out = np.zeros((a.size, 4, 2), dtype=np.float64)
        if not a.size:
            return out
        members = np.unique(np.concatenate([a, b]))
        self._ensure_inbreeding(members, base)
        self._ensure_path_counts(members, base)
        u = np.array([0, 0, 1, 1])
        v = np.array([0, 1, 0, 1])
        alpha = (2 * a[:, None] + u).ravel()
        beta = (2 * b[:, None] + v).ravel()
        counts, weights = self._allele_pair_sums(alpha, beta, base)
        out[:, :, 0] = np.asarray(counts, dtype=np.float64).reshape(-1, 4)
        out[:, :, 1] = weights.reshape(-1, 4)
        return out

    def coalescence_tally(self, a: int, b: int, base_generation: int | None = None
                          ) -> dict[tuple[str, str], tuple[int, float]]:
        """Per side pair ``(u, v)``, the number of possible coalescence paths and the sum of
        ``2^-|C|`` over them (``\\widehat\\Theta^{(uv)}_{ab}``), computed without listing the
        paths (see :meth:`coalescence_tally_pairs`)."""
        a, b = int(self._genetic(a)), int(self._genetic(b))
        base = self._base(base_generation)
        self._ensure_inbreeding(np.array([a, b]), base)
        self._ensure_path_counts(np.array([a, b]), base)
        alpha = np.array([2 * a, 2 * a, 2 * a + 1, 2 * a + 1])
        beta = np.array([2 * b, 2 * b + 1, 2 * b, 2 * b + 1])
        counts, weights = self._allele_pair_sums(alpha, beta, base)
        keys = [(x, y) for x in _SIDES for y in _SIDES]
        return {key: (int(c), float(w)) for key, c, w in zip(keys, counts, weights)}

    # -- kinship --------------------------------------------------------------------------

    def _base(self, base_generation: int | str | None) -> int:
        """The generation at or before which everyone is a founder (below every individual
        when ``base_generation`` is None); a relative base (``"latest-k"``) counts back from the
        latest generation of this pedigree (`resolve_base_generation`)."""
        if base_generation is not None:
            return int(resolve_base_generation(base_generation, self.latest_generation))
        return int(self.generation.min()) - 1 if self.n else -1

    @property
    def latest_generation(self) -> int:
        """The latest (youngest) generation of the pedigree; -1 when it is empty."""
        return int(self.generation.max()) if self.n else -1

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
        The values of the classical recursion (expand the member of the later generation into
        its parents), computed as Henderson's ``phi(a, b) = sum_s T_as T_bs D_s / 2`` over the
        common ancestors ``s``: ``T_as`` is the expected fraction of ``a``'s genome inherited
        from ``s`` (``2^-steps`` summed over routes) and ``D_s`` the Mendelian-sampling
        variance of ``s``, ``1 - (2 + F_mother + F_father)/4`` (unknown parents count as
        non-inbred founders). The ``F`` of every ancestor of the pairs is computed first, one
        generation at a time from the oldest, and kept (one value per individual and base
        generation). Each member's ancestry is traced once per chunk of pairs, so time and
        memory grow with the sizes of the members' ancestries (at most ``2^(G+1)``, and linear
        in ``G`` once an ancestry spans whole generations), not with ancestor pairs.
        """
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        shape = a.shape
        a, b = self._genetic(a.ravel()), self._genetic(b.ravel())
        base = self._base(base_generation)
        if not a.size:
            return np.zeros(shape, dtype=np.float64)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        uniq, inv = np.unique(lo * self.n + hi, return_inverse=True)
        ua, ub = uniq // self.n, uniq % self.n
        self._ensure_inbreeding(np.concatenate([ua, ub]), base)
        return self._kinship_pairs(ua, ub, base)[inv].reshape(shape)

    def inbreeding(self, individuals, base_generation: int | None = None) -> np.ndarray:
        """Inbreeding coefficient ``F_i = phi(mother_i, father_i)`` (0 when a parent is unknown
        or the individual is at or before ``base_generation``)."""
        ind = _as_index(individuals, "individuals")
        if ind.size == 0:
            return np.zeros(0, dtype=np.float64)
        base = self._base(base_generation)
        F = self._ensure_inbreeding_targets(ind, base)
        return F[ind].copy()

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

        ind = self._genetic(_as_index(individuals, "individuals"))
        k = ind.size
        base = self._base(base_generation)
        gen, mo, fa = self.generation, self._kmother, self._kfather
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


    # -- kinship within a depth -----------------------------------------------------------

    def kinship_within(self, a, b, depth: int) -> np.ndarray:
        """Kinship of each pair ``(a[k], b[k])`` through common ancestors within ``depth``
        generations of the younger member: :meth:`kinship` with base generation
        ``max(generation[a[k]], generation[b[k]]) - depth``.

        Parameters
        ----------
        a, b : (k,) int
            Global indices; broadcast against each other.
        depth : int
            Generations above the younger member of a pair that count.

        Returns
        -------
        (k,) float64

        Notes
        -----
        Everyone of generation ``max(g_a, g_b) - depth`` or earlier is treated as an unrelated,
        non-inbred founder, so the work per person is bounded by its ancestors within ``depth``
        generations (at most ``2^(depth+1) - 1``; the older member, fewer), whatever the size of
        the pedigree. Equal to :meth:`kinship` for every pair whose ancestry within that window
        ends in true founders; otherwise it leaves out what the pair shares through earlier
        ancestors, which matters only for pairs related through several remote lines.
        """
        depth = self._check_depth(depth)
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        shape = a.shape
        a, b = a.ravel(), b.ravel()
        out = np.zeros(a.size, dtype=np.float64)
        top = np.maximum(self.generation[a], self.generation[b]) if a.size else a
        for g in np.unique(top):
            k = np.flatnonzero(top == g)
            out[k] = self.kinship(a[k], b[k], base_generation=int(g) - depth)
        return out.reshape(shape)

    def kinship_matrix_within(self, rows, cols=None, *, depth: int, min_kinship: float = 0.0,
                              chunk: int = 20_000):
        """Sparse kinship of ``rows`` against ``cols`` through common ancestors within ``depth``
        generations of the younger member of each pair (as :meth:`kinship_within`).

        Parameters
        ----------
        rows : (r,) int
            Global indices of the rows.
        cols : (c,) int, optional
            Global indices of the columns (default ``rows``).
        depth : int
            Generations above the younger member of a pair that count.
        min_kinship : float
            Keep only entries at least this (default: every nonzero entry).
        chunk : int
            Rows computed at a time; only the kept entries of a chunk are stored.

        Returns
        -------
        scipy.sparse.csr_matrix, (r, c) float64

        Notes
        -----
        For each generation ``y``, the pairs whose younger member is of generation ``y`` are
        computed as in :meth:`kinship_matrix` with base generation ``y - depth``: Henderson's
        ``2 Phi = T D T'``, each person traced up to the base only (an older member at or before
        the base is not traced at all).
        """
        import scipy.sparse as sp

        depth = self._check_depth(depth)
        rows = self._genetic(_as_index(rows, "rows"))
        cols = rows if cols is None else self._genetic(_as_index(cols, "cols"))
        shape = (rows.size, cols.size)
        gr, gc = self.generation[rows], self.generation[cols]
        floor = min_kinship if min_kinship > 0 else 1e-15
        pr, pc, pv = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0)]
        for y in np.unique(np.concatenate([gr, gc])):
            base = int(y) - depth
            for ri, ci in ((np.flatnonzero(gr == y), np.flatnonzero(gc <= y)),
                           (np.flatnonzero(gr < y), np.flatnonzero(gc == y))):
                if not ri.size or not ci.size:
                    continue
                r, c, v = self._kinship_block(rows[ri], cols[ci], base, floor, chunk)
                pr.append(ri[r])
                pc.append(ci[c])
                pv.append(v)
        return sp.csr_matrix((np.concatenate(pv), (np.concatenate(pr), np.concatenate(pc))),
                             shape=shape)

    @staticmethod
    def _check_depth(depth) -> int:
        d = int(depth)
        if d != depth or d < 0:
            raise ValueError(f"depth must be a nonnegative integer, got {depth!r}")
        return d

    def _trace_to_base(self, ids: np.ndarray, base: int):
        """Sparse ``(ids.size, n)`` matrix ``T``: the expected fraction of the genome of each of
        ``ids`` inherited from each ancestor, tracing up to ``base`` (as in
        :meth:`kinship_matrix`)."""
        import scipy.sparse as sp

        n, gen, mo, fa = self.n, self.generation, self._kmother, self._kfather
        k = ids.size
        fr, fn, fw = np.arange(k, dtype=np.int64), ids, np.ones(k)
        parts = [(fr, fn, fw)]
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
                key, inv = np.unique(fr * np.int64(n) + fn, return_inverse=True)
                fw = np.bincount(inv.reshape(-1), weights=fw, minlength=key.size)
                fr, fn = key // n, key % n
                parts.append((fr, fn, fw))
        r, c, w = (np.concatenate(x) for x in zip(*parts))
        t = sp.csr_matrix((w, (r, c)), shape=(k, n))
        t.sum_duplicates()
        return t

    def _kinship_block(self, rows, cols, base: int, floor: float, chunk: int):
        """Entries at least ``floor`` of the kinship (relative to ``base``) of ``rows`` against
        ``cols``: ``(row positions, column positions, values)``."""
        import scipy.sparse as sp

        gen, mo, fa = self.generation, self._kmother, self._kfather
        tc = self._trace_to_base(cols, base)
        anc = np.unique(tc.indices)
        ta = []
        for lo in range(0, rows.size, chunk):
            ta.append(self._trace_to_base(rows[lo:lo + chunk], base))
        anc = np.unique(np.concatenate([anc] + [t.indices for t in ta]))
        inner = anc[gen[anc] > base]
        parents = np.concatenate([mo[inner], fa[inner]])
        parents = np.unique(parents[parents >= 0])
        F = self.inbreeding(parents, base)
        d = np.zeros(self.n, dtype=np.float64)
        d[anc] = 1.0
        for par in (mo, fa):
            ok = par[inner] >= 0
            d[inner[ok]] -= 0.25 * (1.0 + F[np.searchsorted(parents, par[inner[ok]])])
        right = (sp.diags(0.5 * d) @ tc.T).tocsr()
        pr, pc, pv = [], [], []
        for j, t in enumerate(ta):
            a = (t @ right).tocoo()
            keep = a.data >= floor
            pr.append(a.row[keep] + j * chunk)
            pc.append(a.col[keep])
            pv.append(a.data[keep])
        return np.concatenate(pr), np.concatenate(pc), np.concatenate(pv)
