"""Genome stores: the genome of the whole population across generations (design section 4.6)."""

from __future__ import annotations

import copy
import numbers
import warnings
from abc import ABC, abstractmethod
from typing import Iterator

import numpy as np

from ._lazy import kernels as _k
from .founders import FounderHaplotypes
from .map import GenomeMap, recombination_fraction
from .mosaic import Mosaic, compose, concat
from .mutation import Mutations
from .transmission import (
    KeyedTransmission,
    Transmission,
    UnlinkedTransmission,
    draw_site_strands,
    draw_transmission,
    draw_transmission_rows,
    draw_unlinked_transmission,
    site_bounds,
    site_transmission,
    strand_bits_of,
)

__all__ = ["GenomeStore", "GenotypeReader", "MosaicStore", "KeyedFullDraw", "CROSSOVER_DRAWS", "DenseStore", "make_store", "decode_mosaic",
           "mean_adjacent_recombination", "SITE_RESOLUTION_THRESHOLD", "genome_resolution"]

_PARENTS = {"mother": 0, "father": 1}

#: Sites decoded per kernel call: keeps the founder columns being read cache-resident.
DECODE_BLOCK = 8192

#: Generations whose haplotypes at the tracked sites a `MosaicStore` keeps (`track_sites`): the
#: latest and its parents, which is what the trait engine and the next meiosis read.
TRACKED_GENERATIONS = 2

#: ``MosaicStore(resolution="auto")`` works at site resolution when the mean recombination
#: fraction between adjacent sites (`mean_adjacent_recombination`) is at least this.
SITE_RESOLUTION_THRESHOLD = 0.4

#: When a `MosaicStore` composes a new generation's mosaics (its ``compose`` option).
COMPOSE_MODES = ("auto", "eager", "on_demand")

#: How a `MosaicStore` draws a generation's crossovers (its ``crossover_draw`` option).
CROSSOVER_DRAWS = ("stream", "keyed")

#: What a `MosaicStore` keeps of a generation's stream-drawn crossovers (its ``records`` option).
RECORD_MODES = ("stored", "replay")


class _ReplayRecord:
    """A generation's stream-drawn records, kept as the state of its random stream before the
    draw (``MosaicStore(records="replay")``): `full` draws them again from that state, the same
    records bit for bit. ``source`` maps gamete ``q`` to the drawn gamete it copies (identical
    twins); ``held`` is the drawn record while `add_generation` still needs it."""

    def __init__(self, map: GenomeMap, site: bool, bit_generator: type, state: dict,
                 n_drawn: int, source: np.ndarray | None = None, held=None) -> None:
        self.map, self.site = map, site
        self.bit_generator, self.state = bit_generator, state
        self.n_drawn = int(n_drawn)
        self.source = source
        self.n_gametes = self.n_drawn if source is None else int(source.shape[0])
        self.held = held

    def _rng(self) -> np.random.Generator:
        bg = self.bit_generator()
        bg.state = self.state
        return np.random.Generator(bg)

    def drawn(self):
        """The records as drawn (before ``source``)."""
        if self.held is not None:
            return self.held
        if self.site:
            return draw_site_strands(self.map, self.n_drawn, self._rng())
        return draw_transmission(self.map, self.n_drawn, self._rng())

    def full(self):
        t = self.drawn()
        return t if self.source is None else t.take(self.source)

    def take(self, gametes):
        """The records of ``gametes``: at tick resolution only their crossovers are placed
        (all the generation's random numbers are still drawn)."""
        rows = np.asarray(gametes, dtype=np.int64)
        rows = rows if self.source is None else self.source[rows]
        if self.held is not None or self.site:
            return self.drawn().take(rows)
        return draw_transmission_rows(self.map, self.n_drawn, self._rng(), rows)

    def select(self, gametes) -> "_ReplayRecord":
        rows = np.asarray(gametes, dtype=np.int64)
        src = rows if self.source is None else self.source[rows]
        return _ReplayRecord(self.map, self.site, self.bit_generator, self.state, self.n_drawn,
                             src, self.held)

    def release(self) -> None:
        self.held = None


def genome_resolution(store: "GenomeStore") -> str:
    """What a store resolves, for provenance: ``"tick"`` or ``"site"`` for a `MosaicStore`
    (its ``resolution``; at ``"site"``, IBD segment boundaries lie midway between adjacent
    sites), ``"dense"`` for a `DenseStore` (alleles per site, no IBD)."""
    return getattr(store, "resolution", "dense")


def mean_adjacent_recombination(map: GenomeMap) -> float:
    """Mean recombination fraction between adjacent sites of ``map``.

    The map's map function (`recombination_fraction`: Haldane's ``(1 - exp(-2 d)) / 2``, or the
    gamma model's with crossover interference) for adjacent sites ``d`` Morgans apart on one
    chromosome, 1/2 for sites on different chromosomes (and for every pair on an unlinked map);
    0.0 with fewer than two sites. 1/2 means the sites are effectively unlinked.
    """
    if map.n_sites < 2:
        return 0.0
    if map.unlinked:
        return 0.5
    same = map.chrom[1:] == map.chrom[:-1]
    d = np.maximum(np.diff(map.pos_cm), 0.0) / 100.0
    r = np.where(same, recombination_fraction(d, map.interference_nu), 0.5)
    return float(r.mean())


class _Sites:
    """A resolved site selection: a contiguous range or a sorted index array."""

    __slots__ = ("is_range", "start", "stop", "idx", "ticks", "m")

    def __init__(self, map: GenomeMap, sites) -> None:
        n = map.n_sites
        self.idx = None
        if sites is None:
            sites = slice(0, n)
        if isinstance(sites, slice):
            start, stop, step = sites.indices(n)
            if step == 1:
                self.is_range = True
                self.start, self.stop = start, max(start, stop)
                self.ticks = map.ticks[self.start:self.stop]
                self.m = self.stop - self.start
                return
            if step < 0:
                raise ValueError("sites must be in increasing order")
            sites = np.arange(start, stop, step)
        idx = np.asarray(sites)
        if idx.ndim != 1:
            raise ValueError("sites must be None, a slice or a 1-D sorted integer array")
        if idx.size and idx.dtype.kind not in "iu":
            raise TypeError("sites must hold integers")
        idx = idx.astype(np.int64, copy=False)
        if idx.size:
            if np.any(np.diff(idx) < 0):
                raise ValueError("sites must be sorted")
            if idx[0] < 0 or idx[-1] >= n:
                raise IndexError(f"site index out of range [0, {n})")
        self.is_range = False
        self.start = self.stop = 0
        self.idx = idx
        self.ticks = map.ticks[idx]
        self.ticks.setflags(write=False)
        self.m = idx.shape[0]

    @classmethod
    def range(cls, map: GenomeMap, start: int, stop: int) -> "_Sites":
        return cls(map, slice(start, stop))

    def blocks(self, width: int) -> Iterator[tuple[int, int]]:
        """Column ranges ``[c0, c1)`` of at most ``width`` sites; range edges on multiples of 8."""
        if self.is_range:
            edges = [self.start]
            nxt = (self.start // width + 1) * width
            while nxt < self.stop:
                edges.append(nxt)
                nxt += width
            edges.append(self.stop)
            for a, b in zip(edges[:-1], edges[1:]):
                yield a - self.start, b - self.start
        else:
            for c0 in range(0, self.m, width):
                yield c0, min(self.m, c0 + width)


def _readonly_c(a: np.ndarray) -> np.ndarray:
    """A read-only C-contiguous view (copy only if not contiguous): one kernel signature."""
    v = np.ascontiguousarray(a).view()
    v.setflags(write=False)
    return v


def _tick_index(ticks: np.ndarray, finer: int = 0) -> tuple[np.ndarray, int]:
    """Bucket index of sorted ticks (about ``2**finer`` buckets per site) for the kernels."""
    w = ticks.shape[0]
    span = int(ticks[-1]) - int(ticks[0]) + 1
    shift = max(0, (-(-span // w) - 1).bit_length() - finer)
    table = np.empty(((span - 1) >> shift) + 2, dtype=np.int64)
    _k.build_tick_index(ticks, shift, table)
    return table, shift


def _hap_rows(local: np.ndarray) -> np.ndarray:
    """(n, 2) int64 mosaic rows ``2l, 2l+1`` of local individual indices ``l``."""
    rows = np.empty((local.shape[0], 2), dtype=np.int64)
    rows[:, 0] = 2 * local
    rows[:, 1] = 2 * local + 1
    return rows


def _interleave(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(2 * a.shape[0], dtype=np.int64)
    out[0::2] = a
    out[1::2] = b
    return out


class _Prep(list):
    """What `GenomeStore._prepare` resolved for a request, plus the requested individuals.

    A `MosaicStore` resolves it when mosaics are first decoded (``resolved``)."""

    __slots__ = ("ind", "resolved", "_scratch", "_bed_inv")

    def __init__(self, parts: list, ind: np.ndarray) -> None:
        super().__init__(parts)
        self.ind = ind
        self.resolved = False
        self._scratch: tuple[np.ndarray, np.ndarray] | None = None
        self._bed_inv: np.ndarray | None = None


def _in_sorted(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(len(x),) bool: which of ``x`` are in sorted ``ref``."""
    if ref.shape[0] == 0:
        return np.zeros(x.shape[0], dtype=bool)
    pos = np.minimum(np.searchsorted(ref, x), ref.shape[0] - 1)
    return ref[pos] == x


def _concat_records(parts: list):
    """Concatenate records of one kind (gametes in order)."""
    if isinstance(parts[0], UnlinkedTransmission):
        return UnlinkedTransmission(np.concatenate([p.strand_bits for p in parts]))
    off = [np.zeros(1, dtype=np.int64)]
    base = 0
    for p in parts:
        off.append(p.offsets[1:] + base)
        base += int(p.offsets[-1])
    return Transmission(np.concatenate([p.start for p in parts]), np.concatenate(off),
                        np.concatenate([p.switches for p in parts]))


def _flip_tracked_bits(H: np.ndarray, mut: Mutations, tracked: np.ndarray) -> None:
    """Flip the bits of (n, 2, W) uint64 haplotype words ``H`` at the de novo mutations of
    ``mut`` that fall on the tracked sites ``tracked`` (sorted)."""
    sites = mut.sites.astype(np.int64)
    pos = np.searchsorted(tracked, sites)
    hit = pos < tracked.shape[0]
    hit[hit] = tracked[pos[hit]] == sites[hit]
    if not hit.any():
        return
    q = mut.gamete_of()[hit]
    pos = pos[hit]
    bits = np.left_shift(np.uint64(1), (pos & 63).astype(np.uint64))
    np.bitwise_xor.at(H, (q >> 1, q & 1, pos >> 6), bits)


def _clone_gametes(clone, mother: np.ndarray, father: np.ndarray) -> np.ndarray:
    """Gamete rows (maternal ``2 j``, paternal ``2 j + 1``) with offspring ``j`` taking the
    gametes of offspring ``clone[j]`` where ``clone[j] >= 0`` (see `GenomeStore.add_generation`)."""
    n = mother.shape[0]
    c = np.asarray(clone, dtype=np.int64).reshape(-1)
    if c.shape != (n,):
        raise ValueError(f"clone must have one entry per offspring ({n}), got {c.shape}")
    j = np.flatnonzero(c >= 0)
    i = c[j]
    if i.size and (i.max() >= n or (c[i] >= 0).any()):
        raise ValueError("clone must name offspring of this generation that are not clones "
                         "themselves")
    if (mother[i] != mother[j]).any() or (father[i] != father[j]).any():
        raise ValueError("an offspring can only be a clone of an offspring of the same parents")
    rows = np.arange(2 * n, dtype=np.int64)
    rows[2 * j] = 2 * i
    rows[2 * j + 1] = 2 * i + 1
    return rows


class KeyedFullDraw(UserWarning):
    """A store with keyed crossovers drew a whole generation's crossovers at `add_generation`
    (the default ``MosaicStore(crossover_draw="keyed")``)."""


class GenomeStore(ABC):
    """The genome of the whole population across generations.

    Generation 0 holds the ``N0 = K/2`` founders (global indices ``0..N0-1``); each
    `add_generation` appends a contiguous block of individuals. Individual ``i``'s haplotype 0
    is its maternal gamete, haplotype 1 its paternal one.

    Common conventions: ``individuals`` is a 1-D int array of global indices in any order
    (repeats allowed; a ``slice`` of global indices is also accepted); ``sites`` is ``None``
    (all), a slice, or a sorted int array.

    Attributes
    ----------
    map : GenomeMap
    founders : FounderHaplotypes
    n_sites : int
    generation_slices : list[slice]
        Global index range of each generation.
    """

    def __init__(self, map: GenomeMap, founders: FounderHaplotypes) -> None:
        if not isinstance(map, GenomeMap):
            raise TypeError("map must be a GenomeMap")
        if not isinstance(founders, FounderHaplotypes):
            raise TypeError("founders must be FounderHaplotypes")
        if founders.n_sites != map.n_sites:
            raise ValueError("founders and map have different numbers of sites")
        if founders.n_haplotypes % 2:
            raise ValueError("founders must hold an even number of haplotypes")
        self.map = map
        self.founders = founders
        self.n_sites = map.n_sites
        n0 = founders.n_haplotypes // 2
        self.generation_slices: list[slice] = [slice(0, n0)]
        self._starts = np.zeros(1, dtype=np.int64)
        self._mother: list[np.ndarray | None] = [None]
        self._father: list[np.ndarray | None] = [None]
        self._records: list[Transmission | UnlinkedTransmission | None] = [None]
        # de novo mutations of each generation (None: none were given, the usual case)
        self._mutations: list[Mutations | None] = [None]

    # -- bookkeeping -------------------------------------------------------------------------

    @property
    def n_individuals(self) -> int:
        """Number of individuals over all generations so far."""
        return int(self.generation_slices[-1].stop)

    @property
    def n_generations(self) -> int:
        """Number of generations, founders included."""
        return len(self.generation_slices)

    def generation_of(self, individuals) -> np.ndarray:
        """(n,) int64 generation index of each individual."""
        ind = self._as_individuals(individuals)
        return np.searchsorted(self._starts, ind, side="right").astype(np.int64) - 1

    def parents(self, individuals) -> tuple[np.ndarray, np.ndarray]:
        """``(mother, father)`` global indices of each individual (-1 for founders)."""
        ind = self._as_individuals(individuals)
        return self._parent_ids(ind, 0), self._parent_ids(ind, 1)

    def transmission(self, generation: int) -> Transmission | UnlinkedTransmission:
        """The transmission record that produced ``generation`` (>= 1; negative from the latest)."""
        g = self._generation_index(generation)
        if g == 0:
            raise ValueError("the founders have no transmission record")
        if self._records[g] is None:
            raise ValueError(f"the record of generation {g} was dropped by retain")
        return self._records[g]

    def mutations(self, generation: int) -> Mutations | None:
        """The de novo mutations given to `add_generation` for ``generation`` (>= 1; negative
        from the latest), or None if there were none (always, at mutation rate 0)."""
        g = self._generation_index(generation)
        if g == 0:
            raise ValueError("the founders have no mutation record")
        return self._mutations[g]

    @property
    def has_mutations(self) -> bool:
        """Whether any generation was given de novo mutations."""
        return any(m is not None for m in self._mutations)

    def _generation_index(self, g) -> int:
        n = self.n_generations
        if not isinstance(g, numbers.Integral):
            raise TypeError("generation indices must be integers")
        g = int(g)
        if g < 0:
            g += n
        if not 0 <= g < n:
            raise IndexError(f"generation out of range for {n} generations")
        return g

    def _resolve_generations(self, generations) -> set[int]:
        if isinstance(generations, numbers.Integral):
            k = int(generations)
            if k < 1:
                raise ValueError("must retain at least the latest generation")
            return set(range(max(0, self.n_generations - k), self.n_generations))
        return {self._generation_index(g) for g in generations}

    def _as_individuals(self, individuals) -> np.ndarray:
        if isinstance(individuals, slice):
            return np.arange(*individuals.indices(self.n_individuals), dtype=np.int64)
        ind = np.asarray(individuals)
        if ind.ndim != 1:
            raise ValueError("individuals must be a 1-D integer array")
        if ind.size == 0:
            return np.zeros(0, dtype=np.int64)
        if ind.dtype.kind not in "iu":
            raise TypeError("individuals must hold integer global indices")
        ind = ind.astype(np.int64, copy=False)
        if ind.min() < 0 or ind.max() >= self.n_individuals:
            raise IndexError(f"individual index out of range [0, {self.n_individuals})")
        return ind

    def _parent_ids(self, ind: np.ndarray, which: int) -> np.ndarray:
        src = self._mother if which == 0 else self._father
        out = np.full(ind.shape[0], -1, dtype=np.int64)
        gens = np.searchsorted(self._starts, ind, side="right") - 1
        for g in np.unique(gens):
            if g == 0:
                continue
            sel = gens == g
            out[sel] = src[g][ind[sel] - self._starts[g]]
        return out

    # -- adding generations ------------------------------------------------------------------

    def add_generation(self, mother: np.ndarray, father: np.ndarray, rng: np.random.Generator,
                       transmission: Transmission | UnlinkedTransmission | None = None,
                       clone: np.ndarray | None = None,
                       mutations: Mutations | None = None) -> None:
        """Append ``n`` offspring of the given parents.

        Parameters
        ----------
        mother, father : (n,) int64
            Global indices of existing individuals.
        rng : numpy.random.Generator
            Source of the transmission draw (unused when ``transmission`` is given).
        transmission : Transmission or UnlinkedTransmission, optional
            Records of the ``2n`` gametes (maternal then paternal per offspring), bypassing the
            draw. Must match the map: `Transmission` for a linked map, `UnlinkedTransmission`
            for an unlinked one (a site-resolution `MosaicStore` also takes the strand bits at
            the sites as an `UnlinkedTransmission`).
        clone : (n,) int, optional
            ``clone[j] = i`` gives offspring ``j`` the two gametes of offspring ``i`` of the same
            generation (identical twins: one genome); -1 keeps ``j``'s own. Applied to the drawn
            records after the draw, which is unchanged; the stored record holds the copies.
            Offspring ``i`` must have the same parents as ``j`` and must not be a clone itself.
        mutations : Mutations, optional
            De novo mutations of the ``2n`` gametes (`genome.mutation.draw_mutations`): each
            flips the allele the gamete copied at its site. None (the default) adds none, and
            the store then does exactly what it does without a mutation model. With ``clone``,
            a clone takes the mutations of the gametes it copies.
        """
        mother = self._as_individuals(mother)
        father = self._as_individuals(father)
        if mother.shape != father.shape:
            raise ValueError("mother and father must have the same length")
        n = mother.shape[0]
        pog = _interleave(mother, father)
        if transmission is None:
            transmission = self._draw_record(2 * n, rng)
        else:
            self._check_transmission(transmission, 2 * n)
            transmission = self._own_record(transmission)
        if mutations is not None:
            self._check_mutations(mutations, 2 * n)
        if clone is not None:
            rows = _clone_gametes(clone, mother, father)
            transmission = (transmission.select(rows)
                            if isinstance(transmission, (KeyedTransmission, _ReplayRecord))
                            else transmission.take(rows))
            if mutations is not None:
                mutations = mutations.take(rows)
        g = self.n_generations
        self._add(g, pog, transmission, mutations)
        start = self.n_individuals
        self.generation_slices.append(slice(start, start + n))
        self._starts = np.append(self._starts, start)
        compact = start + n <= np.iinfo(np.int32).max   # parent ids fit in int32
        for arr, lst in ((mother, self._mother), (father, self._father)):
            a = arr.astype(np.int32) if compact else arr.copy()
            a.setflags(write=False)
            lst.append(a)
        self._records.append(transmission)
        self._mutations.append(mutations)
        self._after_add(g)

    def _check_mutations(self, mut, n_gametes: int) -> None:
        if not isinstance(mut, Mutations):
            raise TypeError("mutations must be a Mutations record")
        if mut.n_gametes != n_gametes:
            raise ValueError(f"mutations has {mut.n_gametes} gametes, expected {n_gametes}")
        if mut.n_mutations and int(mut.sites.max()) >= self.n_sites:
            raise ValueError("a mutated site is beyond the last site")

    def _draw_record(self, n_gametes: int, rng: np.random.Generator):
        """Draw the records of ``n_gametes`` gametes, in the form this store keeps."""
        if self.map.unlinked:
            return draw_unlinked_transmission(self.n_sites, n_gametes, rng)
        return draw_transmission(self.map, n_gametes, rng)

    def _own_record(self, t):
        """A given (checked) record in the form this store keeps."""
        return t

    def _check_transmission(self, t, n_gametes: int) -> None:
        if self.map.unlinked:
            if not isinstance(t, UnlinkedTransmission):
                raise TypeError("an unlinked map needs an UnlinkedTransmission")
            if t.strand_bits.shape[1] != (self.n_sites + 7) // 8:
                raise ValueError("strand_bits width does not match the number of sites")
        else:
            if not isinstance(t, Transmission):
                raise TypeError("a linked map needs a Transmission")
            if t.switches.size and int(t.switches.max()) >= self.map.total_ticks:
                raise ValueError("a switch lies beyond the end of the tick axis")
        if t.n_gametes != n_gametes:
            raise ValueError(f"transmission has {t.n_gametes} gametes, expected {n_gametes}")

    @abstractmethod
    def _add(self, g: int, pog: np.ndarray, t, mut: Mutations | None = None) -> None:
        """Build generation ``g`` from parent-of-gamete global ids, records and mutations."""

    def _after_add(self, g: int) -> None:
        """Hook run after generation ``g`` is appended (cache eviction, retention)."""

    def track_sites(self, sites) -> None:
        """Keep the haplotypes of the latest generations at ``sites`` at hand.

        A hint from a caller that will read the same sites every generation (the trait engine
        reads the causal sites). The base implementation does nothing; a `MosaicStore` carries
        the haplotypes at these sites through each meiosis (see `MosaicStore.track_sites`).
        Results never depend on it.
        """

    # -- decoding ----------------------------------------------------------------------------

    @abstractmethod
    def _prepare(self, ind: np.ndarray) -> list:
        """Resolve what is needed to decode ``ind`` (once per request)."""

    @abstractmethod
    def _decode(self, prep: list, n: int, sites: _Sites, what: str) -> np.ndarray:
        """Decode ``what`` in {'haplotypes', 'genotypes', 'origin'} for prepared individuals."""

    def genotypes(self, individuals, sites=None) -> np.ndarray:
        """(n, m) uint8 allele-1 dosage (0/1/2)."""
        ind = self._as_individuals(individuals)
        sv = _Sites(self.map, sites)
        return self._decode(self._prepare(ind), ind.shape[0], sv, "genotypes")

    def haplotypes(self, individuals, sites=None) -> np.ndarray:
        """(n, 2, m) uint8 alleles; ``[:, 0]`` maternal, ``[:, 1]`` paternal."""
        ind = self._as_individuals(individuals)
        sv = _Sites(self.map, sites)
        return self._decode(self._prepare(ind), ind.shape[0], sv, "haplotypes")

    def origin(self, individuals, sites=None) -> np.ndarray:
        """(n, 2, m) int32 founder haplotype id copied at each site."""
        ind = self._as_individuals(individuals)
        sv = _Sites(self.map, sites)
        return self._decode(self._prepare(ind), ind.shape[0], sv, "origin")

    def reader(self, individuals) -> "GenotypeReader":
        """A decoder bound to a fixed set of individuals (see `GenotypeReader`).

        Resolves what decoding the individuals needs once (for a `MosaicStore`, gathering or
        rebuilding their mosaics), so that many calls on different sites of the same
        individuals pay that cost once. Analysis code that walks the genome in blocks (genotype
        views, the trait engine) should hold a reader rather than call `genotypes` per block.
        """
        return GenotypeReader(self, individuals)

    def iter_genotypes(self, individuals, block_size: int = 4096, sites=None
                       ) -> Iterator[tuple[slice, np.ndarray]]:
        """Yield ``(positions, (n, w) uint8 dosages)`` over the sites in blocks.

        ``sites`` is None (all sites), a slice or a sorted int array of site indices; the
        yielded slice indexes positions within ``sites`` (with ``sites=None`` these are the
        site indices themselves). The individuals are resolved once for all blocks.
        """
        block_size = int(block_size)
        if block_size < 1:
            raise ValueError("block_size must be positive")
        rd = self.reader(individuals)
        sv = _Sites(self.map, sites)
        return self._iter_blocks(rd, sv, block_size)

    def _iter_blocks(self, rd: "GenotypeReader", sv: _Sites, block_size: int):
        for s0 in range(0, sv.m, block_size):
            s1 = min(sv.m, s0 + block_size)
            if sv.is_range:
                sel = slice(sv.start + s0, sv.start + s1)
            else:
                sel = sv.idx[s0:s1]
            yield slice(s0, s1), rd.genotypes(sel)

    def allele_freq(self, individuals) -> np.ndarray:
        """(M,) float64 frequency of allele 1 among the individuals' haplotypes."""
        ind = self._as_individuals(individuals)
        if ind.shape[0] == 0:
            raise ValueError("allele_freq needs at least one individual")
        total = np.zeros(self.n_sites, dtype=np.int64)
        block = int(min(65536, max(64, 2**26 // ind.shape[0])))      # about 64 MB per block
        for sl, x in self.iter_genotypes(ind, block_size=block):
            total[sl] = x.sum(axis=0, dtype=np.int64)
        return total / (2.0 * ind.shape[0])

    def untransmitted(self, individuals, parent: str, sites=None) -> np.ndarray:
        """(n, m) uint8 allele of ``parent`` ('mother' or 'father') that was NOT passed on.

        Computed as the parent's dosage minus the allele the individual received from it.
        Raises ``ValueError`` for founders, who have no parents in the store.
        """
        if parent not in _PARENTS:
            raise ValueError("parent must be 'mother' or 'father'")
        k = _PARENTS[parent]
        ind = self._as_individuals(individuals)
        par = self._parent_ids(ind, k)
        if np.any(par < 0):
            raise ValueError("founders have no parents in the store")
        sv = _Sites(self.map, sites)
        dose = self._decode(self._prepare(par), par.shape[0], sv, "genotypes")
        got = self._decode(self._prepare(ind), ind.shape[0], sv, "haplotypes")[:, k, :]
        dose -= got
        return dose

    # -- per-meiosis truth -------------------------------------------------------------------

    def meioses(self, individuals) -> Transmission | UnlinkedTransmission:
        """The records of the meioses that made ``individuals``: row ``2*i`` is the gamete
        individual ``i`` (its position in ``individuals``) got from its mother, row ``2*i+1``
        the one from its father.

        Strand 0/1 is the parent's haplotype 0 (the one it got from its own mother) / 1. Works
        for every non-founder, whether sampled into a cohort or not. A `Transmission` on a
        linked map (at site resolution, the site-resolution record; see `MosaicStore`), an
        `UnlinkedTransmission` on an unlinked one. Raises ``ValueError`` for founders.
        """
        ind = self._as_individuals(individuals)
        gens = self.generation_of(ind)
        if np.any(gens == 0):
            raise ValueError("founders have no meioses in the store")
        n = ind.shape[0]
        parts, order = [], []
        for g in np.unique(gens):
            if self._records[g] is None:
                raise ValueError(f"the record of generation {g} was dropped by retain")
            pos = np.flatnonzero(gens == g)
            local = ind[pos] - self._starts[g]
            parts.append(self._view_record(self._records[g].take(_interleave(2 * local,
                                                                              2 * local + 1))))
            order.append(_interleave(2 * pos, 2 * pos + 1))
        if n == 0:
            return self._view_record(self._empty_record())
        rows = np.concatenate(order)
        rec = parts[0] if len(parts) == 1 else _concat_records(parts)
        inv = np.empty_like(rows)
        inv[rows] = np.arange(rows.shape[0])
        return rec.take(inv)

    def transmitted_strands(self, individuals, sites=None) -> np.ndarray:
        """(n, 2, m) uint8: which haplotype of its mother (``[:, 0]``) and of its father
        (``[:, 1]``) each individual received at each site, 0 for the parent's maternal
        haplotype and 1 for its paternal one (see `meioses`)."""
        rec = self.meioses(individuals)
        sv = _Sites(self.map, sites)
        if isinstance(rec, Transmission):
            rec = strand_bits_of(rec, self.map)
        st = rec.strand(self.n_sites)
        st = st[:, sv.start:sv.stop] if sv.is_range else st[:, sv.idx]
        return st.reshape(-1, 2, st.shape[1])

    def crossovers(self, individuals) -> dict:
        """The crossovers of the meioses that made ``individuals``, one row per crossover.

        Returns a dict of equal-length arrays: ``individual`` (position in ``individuals``),
        ``parent`` (0 mother, 1 father; the parent's sex, so the map the meiosis used),
        ``chrom``, ``tick``, ``pos_cm`` (sex-averaged cM from the chromosome's start) and
        ``pos_cm_parent`` (the same place on the parent's sex-specific map; equal to
        ``pos_cm`` on a map without sex-specific maps). Rows are sorted by individual, parent
        and position.

        The independent-assortment switches at chromosome starts are not crossovers and are
        left out (a crossover drawn at exactly a chromosome's first tick is indistinguishable
        from one and is left out too; it changes no site). At site resolution a crossover's
        position is the midpoint between the two sites it separates, and an even number of
        crossovers between two adjacent sites leaves no trace. Linked maps only.
        """
        if self.map.unlinked:
            raise ValueError("an unlinked map has no crossover positions")
        ind = self._as_individuals(individuals)
        rec = self.meioses(ind)
        cnt = rec.n_switches
        gam = np.repeat(np.arange(rec.n_gametes, dtype=np.int64), cnt)
        tick = rec.switches.astype(np.int64)
        ct = self.map.chrom_ticks.astype(np.int64)
        chrom = np.searchsorted(ct, tick, side="right") - 1
        keep = tick != ct[chrom]
        gam, tick, chrom = gam[keep], tick[keep], chrom[keep]
        pos = (tick - ct[chrom]) * (100.0 / self.map.ticks_per_morgan)
        parent = (gam & 1).astype(np.int8)
        pos_par = pos.copy()
        for k in (0, 1):
            sel = parent == k
            pos_par[sel] = self.map.to_sex_cm(k, chrom[sel], pos[sel])
        return {"individual": gam >> 1, "parent": parent, "chrom": chrom.astype(np.int32),
                "tick": tick.astype(np.uint32), "pos_cm": pos, "pos_cm_parent": pos_par}

    def _view_record(self, t):
        """A stored record in the form `transmission` returns."""
        return t

    def _empty_record(self):
        if self.map.unlinked or getattr(self, "_site", False):
            return UnlinkedTransmission(np.zeros((0, (self.n_sites + 7) // 8), dtype=np.uint8))
        return Transmission(np.zeros(0, np.uint8), np.zeros(1, np.int64), np.zeros(0, np.uint32))

    # -- retention ---------------------------------------------------------------------------

    @abstractmethod
    def retain(self, generations) -> None:
        """Drop what this backend can drop, keeping ``generations`` decodable.

        ``generations`` is an int ``k`` (the latest ``k`` generations) or a sequence of
        generation indices (negative counts from the latest).
        """

    @abstractmethod
    def has_genotypes(self, individuals) -> bool:
        """Whether the genotypes of all the individuals can still be decoded."""


class GenotypeReader:
    """Decoder of one fixed set of individuals of a `GenomeStore`, at any sites.

    Obtained from `GenomeStore.reader`. What decoding needs is resolved once (a `MosaicStore`
    gathers the individuals' mosaics, composing those not at hand, when mosaics are first
    decoded; reads of tracked sites need none), so a reader is the efficient way to decode the
    same individuals block after block. A reader is
    a snapshot: it is not updated if the store later drops the individuals' generation.

    Attributes
    ----------
    store : GenomeStore
    individuals : (n,) int64, read-only
        Global indices, in output row order (repeats allowed).
    n : int
    """

    __slots__ = ("store", "individuals", "n", "_prep")

    def __init__(self, store: GenomeStore, individuals) -> None:
        ind = store._as_individuals(individuals).copy()
        ind.setflags(write=False)
        self.store = store
        self.individuals = ind
        self.n = int(ind.shape[0])
        self._prep = store._prepare(ind)

    def _get(self, sites, what: str) -> np.ndarray:
        sv = _Sites(self.store.map, sites)
        return self.store._decode(self._prep, self.n, sv, what)

    def genotypes(self, sites=None) -> np.ndarray:
        """(n, m) uint8 allele-1 dosages at ``sites`` (None, a slice or a sorted int array)."""
        return self._get(sites, "genotypes")

    def haplotypes(self, sites=None) -> np.ndarray:
        """(n, 2, m) uint8 alleles; ``[:, 0]`` maternal, ``[:, 1]`` paternal."""
        return self._get(sites, "haplotypes")

    def origin(self, sites=None) -> np.ndarray:
        """(n, 2, m) int32 founder haplotype id copied at each site."""
        return self._get(sites, "origin")

    def packed_bed_into(self, sites, out: np.ndarray, out_row0: int) -> None:
        """Decode ``sites`` directly into SNP-major PLINK .bed bytes ``out[out_row0:...]``."""
        sv = _Sites(self.store.map, sites)
        if sv.m == 0 or self.n == 0:
            return
        fn = getattr(self.store, "_decode_bed_into", None)
        if fn is not None:
            fn(self._prep, self.n, sv, out, out_row0)
            return
        x = self.store._decode(self._prep, self.n, sv, "genotypes")
        _k.pack_dosages_bed(np.ascontiguousarray(x, dtype=np.uint8), out, out_row0)

    def __repr__(self) -> str:
        return f"GenotypeReader(n={self.n}, store={type(self.store).__name__})"


# ---------------------------------------------------------------------------------------------
# Decoding mosaics (shared by MosaicStore and decode_mosaic)
# ---------------------------------------------------------------------------------------------

def _decode_parts(fh: FounderHaplotypes, parts: list, n: int, sv: _Sites, what: str,
                  founder_block_bytes: int, ident_rows: np.ndarray,
                  scratch: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Decode ``what`` ('haplotypes', 'genotypes' or 'origin') for ``n`` output rows.

    ``parts`` lists ``(mosaic, hap_rows (p, 2) int64, out_rows (p,) int64)``: output row
    ``out_rows[i]`` gets mosaic rows ``hap_rows[i]``. Works in blocks of at most `DECODE_BLOCK`
    sites; unpacked founders on a site range are read in place, otherwise each block reads only
    the founder haplotypes its segments use, and at most ``founder_block_bytes`` of them.
    """
    m = sv.m
    if what == "origin":
        out = np.empty((n, 2, m), dtype=np.int32)
        if m and n:
            tix, tsh = _tick_index(sv.ticks)
            for mos, rows, sel in parts:
                _k.decode_origin(mos.offsets, mos.left, mos.founder, rows, sel, sv.ticks,
                                 tix, tsh, out)
        return out
    if hasattr(fh, "alleles_at_origin"):
        return _decode_points(fh, parts, n, sv, what)
    dosage = what == "genotypes"
    out = np.empty((n, m) if dosage else (n, 2, m), dtype=np.uint8)
    if m == 0 or n == 0:
        return out
    # mutated sites (flips) are applied after the founder read, at the flipped sites only
    flips = any(mos.has_flips for mos, _, _ in parts)
    kern = _k.decode_dosage if dosage else _k.decode_haplotypes
    k = fh.n_haplotypes
    direct = not fh.packed and sv.is_range
    if direct:
        f_all = fh.block(0, fh.n_sites)
        width = DECODE_BLOCK
    else:
        if scratch is not None:
            mark, row_of = scratch
        else:
            mark = np.zeros(k, dtype=np.uint8)
            row_of = np.full(k, -1, dtype=np.int32)
        bound = max(8, (founder_block_bytes // max(1, k)) // 8 * 8)
        # founders drawn on demand pay for every (row, stream block) a window reads: they ask
        # for narrower windows, so each window needs fewer rows
        width = min(DECODE_BLOCK, bound, int(getattr(fh, "decode_width", DECODE_BLOCK)))
    for c0, c1 in sv.blocks(width):
        ticks = sv.ticks[c0:c1]
        tix, tsh = _tick_index(ticks)
        need = None
        if direct:
            f_block, f_col0, rmap = f_all, sv.start + c0, ident_rows
        else:
            t_lo, t_hi = int(ticks[0]), int(ticks[-1])
            for mos, rows, sel in parts:
                _k.mark_founders(mos.offsets, mos.left, mos.founder, rows, t_lo, t_hi, mark)
            need = np.flatnonzero(mark)
            mark[need] = 0
            if 2 * need.shape[0] > k:
                need, rmap = None, ident_rows
            else:
                rmap = row_of
                row_of[need] = np.arange(need.shape[0], dtype=np.int32)
        try:
            if not direct:
                if sv.is_range:
                    f_block = fh.block(sv.start + c0, sv.start + c1, need)
                else:
                    f_block = fh.take(sv.idx[c0:c1], need)
                f_block, f_col0 = _readonly_c(f_block), 0
            for mos, rows, sel in parts:
                kern(mos.offsets, mos.left, mos.founder, rows, sel, ticks, tix, tsh, f_block,
                     f_col0, rmap, out, c0)
            if flips:
                cols = (np.arange(sv.start + c0, sv.start + c1, dtype=np.int64) if sv.is_range
                        else np.ascontiguousarray(sv.idx[c0:c1]))
                for mos, rows, sel in parts:
                    if not mos.has_flips:
                        continue
                    if dosage:
                        _k.apply_flips_dosage(mos.offsets, mos.left, mos.founder, mos.flip_offsets,
                                              mos.flip_sites, rows, sel, cols, ticks, f_block,
                                              f_col0, rmap, out, c0)
                    else:
                        _k.apply_flips(mos.flip_offsets, mos.flip_sites, rows, sel, cols, out, c0)
        finally:
            if need is not None:
                row_of[need] = -1
    return out


#: Haplotype-site points per block of `_decode_points` (its origin array is 4 bytes a point).
POINT_BLOCK = 1 << 24


def _decode_points(fh: FounderHaplotypes, parts: list, n: int, sv: _Sites,
                   what: str) -> np.ndarray:
    """`_decode_parts` for founders whose alleles are drawn per point (``fh.alleles_at_origin``,
    the shortcut founders): each block decodes the founder haplotype copied at every
    (haplotype, site) and reads only those founder alleles, rather than every founder row a
    block touches at every site of the block. Flips are applied as in `_decode_parts`."""
    m = sv.m
    dosage = what == "genotypes"
    out = np.empty((n, m) if dosage else (n, 2, m), dtype=np.uint8)
    if m == 0 or n == 0:
        return out
    flips = any(mos.has_flips for mos, _, _ in parts)
    width = max(1, min(DECODE_BLOCK, POINT_BLOCK // (2 * n)))
    for c0, c1 in sv.blocks(width):
        ticks = sv.ticks[c0:c1]
        tix, tsh = _tick_index(ticks)
        cols = (np.arange(sv.start + c0, sv.start + c1, dtype=np.int64) if sv.is_range
                else np.ascontiguousarray(sv.idx[c0:c1]))
        org = np.full((n, 2, c1 - c0), -1, dtype=np.int32)
        for mos, rows, sel in parts:
            _k.decode_origin(mos.offsets, mos.left, mos.founder, rows, sel, ticks, tix, tsh, org)
        hap = fh.alleles_at_origin(org, cols)
        if flips:
            for mos, rows, sel in parts:
                if mos.has_flips:
                    _k.apply_flips(mos.flip_offsets, mos.flip_sites, rows, sel, cols, hap, 0)
        if dosage:
            np.add(hap[:, 0], hap[:, 1], out=out[:, c0:c1])
        else:
            out[:, :, c0:c1] = hap
    return out


def _decode_bed_part(fh: FounderHaplotypes, mos: Mosaic, rows: np.ndarray, inv_rows: np.ndarray,
                     sv: _Sites, founder_block_bytes: int, ident_rows: np.ndarray,
                     out: np.ndarray, out_row0: int,
                     scratch: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """Fused mosaic decode directly to PLINK .bed bytes for a single unflipped mosaic part."""
    if sv.m == 0 or inv_rows.shape[0] == 0:
        return
    k = fh.n_haplotypes
    direct = not fh.packed and sv.is_range
    if direct:
        f_all = fh.block(0, fh.n_sites)
        width = DECODE_BLOCK
    else:
        if scratch is not None:
            mark, row_of = scratch
        else:
            mark = np.zeros(k, dtype=np.uint8)
            row_of = np.full(k, -1, dtype=np.int32)
        bound = max(8, (founder_block_bytes // max(1, k)) // 8 * 8)
        width = min(DECODE_BLOCK, bound, int(getattr(fh, "decode_width", DECODE_BLOCK)))
    for c0, c1 in sv.blocks(width):
        ticks = sv.ticks[c0:c1]
        tix, tsh = _tick_index(ticks)
        need = None
        if direct:
            f_block, f_col0, rmap = f_all, sv.start + c0, ident_rows
        else:
            t_lo, t_hi = int(ticks[0]), int(ticks[-1])
            _k.mark_founders(mos.offsets, mos.left, mos.founder, rows, t_lo, t_hi, mark)
            need = np.flatnonzero(mark)
            mark[need] = 0
            if 2 * need.shape[0] > k:
                need, rmap = None, ident_rows
            else:
                rmap = row_of
                row_of[need] = np.arange(need.shape[0], dtype=np.int32)
        try:
            if not direct:
                if sv.is_range:
                    f_block = fh.block(sv.start + c0, sv.start + c1, need)
                else:
                    f_block = fh.take(sv.idx[c0:c1], need)
                f_block, f_col0 = _readonly_c(f_block), 0
            _k.decode_mosaic_bed(mos.offsets, mos.left, mos.founder, rows, inv_rows, ticks,
                                 tix, tsh, f_block, f_col0, rmap, out, out_row0 + c0)
        finally:
            if need is not None:
                row_of[need] = -1


def decode_mosaic(map: GenomeMap, founders: FounderHaplotypes, mosaic: Mosaic, sites=None,
                  founder_block_bytes: int = 2**28) -> np.ndarray:
    """Alleles of every haplotype of ``mosaic`` at ``sites``: (n_haps, m) uint8.

    For mosaics built outside a store (for example founder haplotypes drawn as mosaics of an
    ancestral panel): ``mosaic.founder`` indexes the haplotypes of ``founders`` and
    ``mosaic.left`` is on ``map``'s tick axis.
    """
    if map.unlinked:
        raise ValueError("decode_mosaic needs a linked map")
    if founders.n_sites != map.n_sites:
        raise ValueError("founders and map have different numbers of sites")
    if mosaic.n_segments and (int(mosaic.founder.max()) >= founders.n_haplotypes
                              or int(mosaic.founder.min()) < 0):
        raise ValueError("mosaic refers to founder haplotypes that do not exist")
    sv = _Sites(map, sites)
    h = mosaic.n_haps
    pairs = (h + 1) // 2
    rows = np.minimum(np.arange(2 * pairs, dtype=np.int64), max(h - 1, 0)).reshape(pairs, 2)
    parts = [(mosaic, rows, np.arange(pairs, dtype=np.int64))] if h else []
    out = _decode_parts(founders, parts, pairs, sv, "haplotypes", founder_block_bytes,
                        np.arange(founders.n_haplotypes, dtype=np.int32))
    return out.reshape(2 * pairs, sv.m)[:h]


# ---------------------------------------------------------------------------------------------
# Mosaic store
# ---------------------------------------------------------------------------------------------

class _Identity:
    """The founders' own labels in a site-resolution store (row ``h`` copies founder ``h``)."""

    __slots__ = ()


_IDENT = _Identity()


#: Rows per block of a trace step (`_trace_step`), and the room each row gets beyond twice
#: its pieces.
_TRACE_BLOCK = 256
_TRACE_ROOM = 64


def _trace_step(args, rows: int, exact: bool = False):
    """One step of `MosaicStore._trace_back`: the new ``(p_off, lo, holder)``.

    One pass into a buffer with room for each block of rows to double its pieces plus 64 per
    row (`kernels.trace_step`), then a copy to exact size; if a block outgrows its room the
    step is redone exactly (count, then fill). ``exact`` counts first (for a step that reaches
    mosaics at hand, where one piece may become many)."""
    p_off = args[0]
    h_dtype = args[2].dtype
    if exact:
        return _trace_exact(args, rows)
    blocks = np.append(np.arange(0, rows, _TRACE_BLOCK, dtype=np.int64), np.int64(rows))
    old = np.diff(p_off[blocks])
    cap = 2 * old + _TRACE_ROOM * np.diff(blocks)
    cap_off = np.zeros(blocks.shape[0], dtype=np.int64)
    np.cumsum(cap, out=cap_off[1:])
    buf_lo = np.empty(int(cap_off[-1]), dtype=np.uint32)
    buf_holder = np.empty(int(cap_off[-1]), dtype=h_dtype)
    rstart = np.zeros(rows, dtype=np.int64)
    counts = np.zeros(rows, dtype=np.int64)
    overflow = np.zeros(blocks.shape[0] - 1, dtype=np.uint8)
    _k.trace_step(*args, blocks, cap_off, buf_lo, buf_holder, rstart, counts, overflow)
    if overflow.any():                  # rare: a block outgrew its room
        del buf_lo, buf_holder
        return _trace_exact(args, rows)
    off = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(counts, out=off[1:])
    out_lo = np.empty(int(off[-1]), dtype=np.uint32)
    out_holder = np.empty(int(off[-1]), dtype=h_dtype)
    _k.trace_gather(rstart, counts, buf_lo, buf_holder, off, out_lo, out_holder)
    return off, out_lo, out_holder


def _trace_exact(args, rows: int):
    """A trace step in two passes: count each row's pieces, then write them."""
    h_dtype = args[2].dtype
    cnt = np.empty(rows, dtype=np.int64)
    _k.trace_count(*args, cnt)
    off = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(cnt, out=off[1:])
    out_lo = np.empty(int(off[-1]), dtype=np.uint32)
    out_holder = np.empty(int(off[-1]), dtype=h_dtype)
    _k.trace_fill(*args, off, out_lo, out_holder)
    return off, out_lo, out_holder


class MosaicStore(GenomeStore):
    """Genome store for linked maps: founder haplotypes plus every generation's records.

    Parameters
    ----------
    map : GenomeMap (linked)
    founders : FounderHaplotypes
    mosaic_cache : int
        Number of most recent generations whose composed mosaics are kept (>= 1), in full
        (with ``compose="eager"``, or when read in bulk) or for the individuals requests asked
        for. Other mosaics are rebuilt on demand, for the requested individuals only, by
        composing forward from the nearest cached generation (or the founders).
    founder_block_bytes : int
        Bound on the unpacked founder alleles held while decoding a block of sites (used when
        the founders are bit-packed or the sites are scattered).
    resolution : {"auto", "tick", "site"}
        What the store resolves between sites. ``"tick"``: exact crossover positions on the
        map's tick axis (records are switch lists, mosaics founder segments; IBD is exact to the
        tick). ``"site"``: only what the sites see, for maps whose adjacent sites are (nearly)
        unlinked, where crossover positions between sites would outnumber the sites and cost
        far more than a dense genome. ``"auto"`` (default) is ``"site"`` when
        `mean_adjacent_recombination` of the map is at least `SITE_RESOLUTION_THRESHOLD` (0.4),
        else ``"tick"``. The value used is the attribute ``resolution``.
    site_cache : bool
        Honor `track_sites` (default True): carry the haplotypes at the tracked sites through
        meiosis as bits, so that reading them does not decode mosaics. False ignores it
        (decoded and cached genotypes are identical; the option exists for benchmarks and tests).
    compose : {"auto", "eager", "on_demand"}
        When a new generation's mosaics are composed. ``"eager"``: every individual's, in
        `add_generation`. ``"on_demand"``: none there; `add_generation` stores the record and
        the parents only, and a request composes the mosaics of the individuals it asks for and
        of their ancestors, oldest first, dropping each generation of ancestors once the last
        generation that takes parents from it is composed. ``"auto"`` (default): on demand,
        except that a generation is composed in `add_generation` when the generation before it
        was read in bulk (at least half of it, for mosaics, genotypes or IBD) since it was
        added, as a trait engine that decodes everyone each generation does; reads of tracked
        sites (`track_sites`) decode no mosaics and do not count. In every mode a generation
        read in bulk is composed in full and cached, and the mosaics of the individuals a
        request asks for are kept, so that the next request for them (a cohort's genotypes,
        then its IBD) composes nothing; both are dropped like the cache (``mosaic_cache``,
        `retain`). Results are identical in all modes: only when and for whom mosaics are
        composed changes. The value used is the attribute ``compose``.
    crossover_draw : {"keyed", "stream"}
        How each generation's crossovers are drawn. ``"keyed"`` (default, D-0158):
        `add_generation` draws only the generation's key (two words from its
        stream) and stores no crossovers; each gamete's crossovers are drawn when a request
        composes its mosaic (or asks for its record), from its own generator keyed by the key,
        the child and the parent (`transmission.draw_keyed_transmission`), so they are the same
        whenever and with whatever else they are drawn. It saves the drawing and the memory of
        the crossovers of people nobody reads (about 25-30% of the time and 40% of the peak
        memory of a UK Biobank-like run). ``"stream"``: all of the generation's meioses from its
        random stream in `add_generation`, and stored (the earlier default; pass it for
        bit-identity with runs made before keyed became the default). Same law in both, different
        numbers: a seed gives other genomes in each mode. In keyed mode, when a whole
        generation's records are needed at `add_generation` (composing eagerly, or `track_sites`,
        as when traits are evaluated every generation and their genotypes can feed back into
        mating), they are drawn in full there, with the same keyed records, and not kept; the
        store then warns once (`KeyedFullDraw`, which says why) and lists the generation in
        ``keyed_full_draws``. The value used is the attribute ``crossover_draw``.
    records : {"stored", "replay"}
        What is kept of a generation's crossovers drawn from its stream (``crossover_draw=
        "stream"`` and records drawn by `add_generation`). ``"stored"`` (default): the records.
        ``"replay"``: the state of the generation's random stream before the draw; a request
        that needs records of the generation draws all its random numbers again from that
        state and, at tick resolution, places only the crossovers of the gametes it needs: the
        same records bit for bit. Saves the records' memory (most of a deep run's) for a
        second pass over the random numbers of each generation a request reaches.
        Results are identical. Records given to `add_generation` and keyed records are kept as
        they are. The value used is the attribute ``records``.

    Notes
    -----
    **Site resolution.** Each record is kept as the strand copied at every site (bits, as in
    `UnlinkedTransmission`), and each cached generation as founder labels per site and haplotype
    (uint16 when there are at most 65,536 founder haplotypes, else int32): memory is O(n x M),
    like a dense store, whatever the map's length. The draws are those of `draw_transmission`
    (the same random numbers, in the same order), so genotypes, haplotypes and `origin` at the
    sites are identical to a ``"tick"`` store's. What is lost is where between two sites the
    strand switched: `transmission` returns the site-resolution record (a switch at
    `transmission.site_bounds` wherever the strand changes between adjacent sites), and
    `mosaics` and the IBD queries see segments whose boundaries lie midway between adjacent
    sites (at the chromosome's start for its first site). IBD is therefore exact at the sites,
    and IBD lengths in cM are those of the sites' midpoint intervals, not of the true crossover
    positions. A record given to `add_generation` is reduced to its strands at the sites.
    """

    #: Requests for individuals whose ancestors are not at hand are traced back from each
    #: haplotype (`_trace_back`) instead of composing every ancestor forward, when the store
    #: allows it (tick resolution, no mutations; see `_can_trace`). Same mosaics; False
    #: composes forward always (for comparison).
    trace_back = True

    def __init__(self, map: GenomeMap, founders: FounderHaplotypes, mosaic_cache: int = 3,
                 founder_block_bytes: int = 2**28, resolution: str = "auto",
                 site_cache: bool = True, compose: str = "auto",
                 crossover_draw: str = "keyed", records: str = "stored") -> None:
        if map.unlinked:
            raise ValueError("MosaicStore needs a linked map; use DenseStore for unlinked maps")
        super().__init__(map, founders)
        self.mosaic_cache = int(mosaic_cache)
        if self.mosaic_cache < 1:
            raise ValueError("mosaic_cache must be at least 1")
        self.founder_block_bytes = int(founder_block_bytes)
        if self.founder_block_bytes < 1:
            raise ValueError("founder_block_bytes must be positive")
        if resolution not in ("auto", "tick", "site"):
            raise ValueError("resolution must be 'auto', 'tick' or 'site'")
        if resolution == "auto":
            resolution = ("site" if mean_adjacent_recombination(map) >= SITE_RESOLUTION_THRESHOLD
                          else "tick")
        self.resolution = resolution
        self._site = resolution == "site"
        k = founders.n_haplotypes
        self._identity = _IDENT if self._site else Mosaic.identity(k)
        self._ident_rows = np.arange(k, dtype=np.int32)
        if compose not in COMPOSE_MODES:
            raise ValueError(f"compose must be one of {COMPOSE_MODES}")
        self.compose = compose
        if crossover_draw not in CROSSOVER_DRAWS:
            raise ValueError(f"crossover_draw must be one of {CROSSOVER_DRAWS}")
        self.crossover_draw = crossover_draw
        self._keyed = crossover_draw == "keyed"
        if records not in RECORD_MODES:
            raise ValueError(f"records must be one of {RECORD_MODES}")
        self.records = records
        self._replay = records == "replay" and not self._keyed
        #: generations whose keyed records were drawn in full in `add_generation`
        self.keyed_full_draws: list[int] = []
        # generation -> composed mosaics of the whole generation
        self._cache: dict = {}
        # generation -> (sorted unique ids, their mosaics): what requests asked for
        self._kept: dict[int, tuple[np.ndarray, object]] = {}
        # compose="auto": the latest generation was read in bulk since it was added
        self._hot = False
        if self._site:
            self._label_dtype = np.dtype(np.uint16 if k <= 65536 else np.int32)
            self._no_labels = np.zeros((0, 0), dtype=self._label_dtype)
            self._bounds = site_bounds(map)
        self.site_cache = bool(site_cache)
        self._tracked: np.ndarray | None = None
        self._tracked_ticks: np.ndarray | None = None
        self._hcache: dict[int, np.ndarray] = {}

    # -- records -----------------------------------------------------------------------------

    def _draw_record(self, n_gametes: int, rng: np.random.Generator):
        if self._keyed:
            key = rng.integers(0, 2**64, size=2, dtype=np.uint64)
            return KeyedTransmission(self.map, key, n_gametes, site=self._site)
        if self._replay:
            bg = rng.bit_generator
            state = copy.deepcopy(bg.state)
            held = (draw_site_strands(self.map, n_gametes, rng) if self._site
                    else draw_transmission(self.map, n_gametes, rng))
            return _ReplayRecord(self.map, self._site, type(bg), state, n_gametes, held=held)
        if self._site:
            return draw_site_strands(self.map, n_gametes, rng)
        return super()._draw_record(n_gametes, rng)

    def _check_transmission(self, t, n_gametes: int) -> None:
        if isinstance(t, KeyedTransmission):
            # another keyed store's records (a population redrawn with new founders)
            if t.map is not self.map and t.map != self.map:
                raise ValueError("keyed records of another map")
            if t.n_gametes != n_gametes:
                raise ValueError(f"transmission has {t.n_gametes} gametes, expected {n_gametes}")
            return
        if self._site and isinstance(t, UnlinkedTransmission):
            # strand bits at the sites: what a site-resolution store keeps (and saves)
            if t.strand_bits.shape[1] != (self.n_sites + 7) // 8:
                raise ValueError("strand_bits width does not match the number of sites")
            if t.n_gametes != n_gametes:
                raise ValueError(f"transmission has {t.n_gametes} gametes, expected {n_gametes}")
            return
        super()._check_transmission(t, n_gametes)

    def _own_record(self, t):
        if isinstance(t, KeyedTransmission):
            return t if t.site == self._site else t.with_site(self._site)
        if not self._site or isinstance(t, UnlinkedTransmission):
            return t
        return strand_bits_of(t, self.map)

    def _view_record(self, t):
        return site_transmission(t, self.map) if self._site else t

    def transmission(self, generation: int) -> Transmission:
        """The transmission record that produced ``generation`` (>= 1; negative from the latest).

        At site resolution, the site-resolution record (see the class notes).
        """
        t = self._full_record(self._generation_index(generation))
        return site_transmission(t, self.map) if self._site else t

    def _full_record(self, g: int):
        """Generation ``g``'s record in the form the store keeps; keyed records drawn now."""
        t = GenomeStore.transmission(self, g)
        return t.full() if isinstance(t, (KeyedTransmission, _ReplayRecord)) else t

    # -- representation: Mosaic (tick resolution) or founder labels (site resolution) --------

    def _take(self, rep, rows: np.ndarray):
        if not self._site:
            return rep.take(rows)
        if rep is _IDENT:
            out = np.empty((rows.shape[0], self.n_sites), dtype=self._label_dtype)
            out[...] = rows[:, None]
            return out
        return rep[rows]

    def _concat(self, pieces: list):
        if not self._site:
            return concat(pieces)
        if not pieces:
            return np.zeros((0, self.n_sites), dtype=self._label_dtype)
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def _compose(self, parents, pidx: np.ndarray, t, mut: Mutations | None = None):
        if not self._site:
            if mut is None and parents.flip_offsets is None:
                return compose(parents, pidx, t)          # no mutation: the plain composition
            return compose(parents, pidx, t, mut, self.map.ticks)
        pidx = np.ascontiguousarray(pidx, dtype=np.int64)
        out = np.empty((pidx.shape[0], self.n_sites), dtype=self._label_dtype)
        if pidx.shape[0]:
            ident = parents is _IDENT
            _k.compose_labels(self._no_labels if ident else parents, ident, pidx,
                              t.strand_bits, out)
        return out

    def _as_mosaic(self, rep, rows: np.ndarray) -> Mosaic:
        """Mosaic of rows ``rows`` of ``rep`` (site resolution: from labels)."""
        if not self._site:
            return rep.take(rows)
        ident = rep is _IDENT
        L = self._no_labels if ident else rep
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        counts = np.empty(rows.shape[0], dtype=np.int64)
        if rows.shape[0]:
            _k.labels_segment_count(L, ident, rows, counts)
        off = np.zeros(rows.shape[0] + 1, dtype=np.int64)
        np.cumsum(counts, out=off[1:])
        left = np.empty(int(off[-1]), dtype=np.uint32)
        founder = np.empty(int(off[-1]), dtype=np.int32)
        if rows.shape[0]:
            _k.labels_segment_fill(L, ident, rows, self._bounds, off, left, founder)
        return Mosaic(off, left, founder)

    # -- mosaics -----------------------------------------------------------------------------

    def _available(self, g: int) -> bool:
        """Whether the mosaics of all of generation ``g`` are at hand."""
        return g == 0 or g in self._cache

    def _generation_mosaic(self, g: int):
        return self._identity if g == 0 else self._cache[g]

    def _generation_size(self, g: int) -> int:
        sl = self.generation_slices[g]
        return int(sl.stop - sl.start)

    @property
    def cached_generations(self) -> list[int]:
        """Generations whose mosaics are currently cached in full (founders are always
        available; mosaics kept for the individuals of past requests are not listed)."""
        return sorted(self._cache)

    def mosaics(self, individuals) -> Mosaic:
        """Mosaic of the individuals' haplotypes: rows ``2r, 2r+1`` for the ``r``-th individual.

        At site resolution, built from the founder labels (segment boundaries midway between
        sites; see the class notes).
        """
        ind = self._as_individuals(individuals)
        uids, inv = np.unique(ind, return_inverse=True)
        rep = self._mosaics_for(uids)
        return self._as_mosaic(rep, _hap_rows(inv.reshape(-1).astype(np.int64)).reshape(-1))

    def ibd_mosaics(self, individuals) -> Mosaic:
        """`mosaics` for exact IBD: the same mosaic, unless the founders carry ancestral labels
        (shortcut founders, `founders.shortcut`; ``founders.ibd_labels``). Then each founder
        piece is replaced by the label mosaic of the founder haplotype over it, so two haplotypes
        are IBD where their labels agree: pedigree IBD (same founder haplotype) and the
        background IBD the founders carry. Without labels the result is `mosaics` itself."""
        mos = self.mosaics(individuals)
        labels = getattr(self.founders, "ibd_labels", None)
        if labels is None:
            return mos
        from ..founders.shortcut import compose_mosaic

        return compose_mosaic(mos, labels, self.map.total_ticks)

    # What composing a generation looks up about its meioses. Composition reads records only
    # through these two methods (a seam for records computed on lookup).

    def _meiosis_parents(self, g: int, local: np.ndarray) -> np.ndarray:
        """Global ids of the parents of gametes ``2l, 2l+1`` of local individuals ``l`` of
        generation ``g`` (mother, then father, per individual)."""
        return _interleave(self._mother[g][local], self._father[g][local])

    def _meiosis_records(self, g: int, gametes: np.ndarray):
        """The records of local gametes ``gametes`` of generation ``g``, in the form
        `_compose` takes."""
        return self._records[g].take(gametes)

    def _meiosis_mutations(self, g: int, gametes: np.ndarray) -> Mutations | None:
        """The de novo mutations of local gametes ``gametes`` of generation ``g`` (None if the
        generation has none)."""
        mut = self._mutations[g]
        return None if mut is None else mut.take(gametes)

    def _missing(self, g: int, ids: np.ndarray) -> np.ndarray:
        """Those of sorted unique ``ids`` (of generation ``g``) whose mosaics are not at hand."""
        if self._available(g):
            return ids[:0]
        kept = self._kept.get(g)
        return ids if kept is None else ids[~_in_sorted(ids, kept[0])]

    def _take_from(self, sources: list, ids: np.ndarray):
        """Rows of sorted unique ``ids`` from ``(ids, rep)`` sources that together hold them
        (at most two, disjoint)."""
        a_ids, a_rep = sources[0]
        inside = _in_sorted(ids, a_ids)
        if inside.all():
            return self._take(a_rep, _hap_rows(np.searchsorted(a_ids, ids)).reshape(-1))
        b_ids, b_rep = sources[1]
        if not inside.any():
            return self._take(b_rep, _hap_rows(np.searchsorted(b_ids, ids)).reshape(-1))
        ia, ib = ids[inside], ids[~inside]
        both = self._concat([self._take(a_rep, _hap_rows(np.searchsorted(a_ids, ia)).reshape(-1)),
                             self._take(b_rep, _hap_rows(np.searchsorted(b_ids, ib)).reshape(-1))])
        order = np.concatenate([np.flatnonzero(inside), np.flatnonzero(~inside)])
        pos = np.empty_like(order)
        pos[order] = np.arange(order.shape[0])
        return self._take(both, _hap_rows(pos).reshape(-1))

    def _gather(self, ids: np.ndarray, built: dict):
        """Rows of sorted unique ``ids`` from the cache, the founders, the kept mosaics or
        ``built``."""
        gens = np.searchsorted(self._starts, ids, side="right") - 1
        pieces = []
        for g in np.unique(gens):
            g = int(g)
            sel = ids[gens == g]
            if self._available(g):
                local = sel - self._starts[g]
                pieces.append(self._take(self._generation_mosaic(g), _hap_rows(local).reshape(-1)))
            else:
                sources = [s for s in (self._kept.get(g), built.get(g)) if s is not None]
                pieces.append(self._take_from(sources, sel))
        return self._concat(pieces)

    def _bulk(self, g: int, n: int) -> bool:
        """Whether a read of ``n`` distinct individuals of generation ``g`` is a bulk read."""
        return g > 0 and 2 * n >= self._generation_size(g)

    def _note_read(self, g: int, n: int) -> None:
        """Record a read of ``n`` distinct individuals' mosaics in generation ``g``."""
        if g == self.n_generations - 1 and self._bulk(g, n):
            self._hot = True

    def _mosaics_for(self, ids: np.ndarray, read: bool = True):
        """Mosaics (site resolution: labels) of sorted unique ``ids``.

        Composes what is not at hand: the missing individuals and their missing ancestors,
        oldest generation first, dropping each generation of ancestors once the last generation
        that takes parents from it is composed. With ``read`` (a request, not internal work),
        the read is noted for ``compose="auto"``, a generation read in bulk and within the
        last ``mosaic_cache`` generations is composed in full and cached, and the requested
        individuals' mosaics are kept.
        """
        if ids.size == 0:
            return self._concat([]) if self._site else Mosaic.identity(0)
        gens = np.searchsorted(self._starts, ids, side="right") - 1
        need: dict[int, np.ndarray] = {}
        targets: dict[int, np.ndarray | None] = {}   # None: the whole generation
        latest = self.n_generations - 1
        for g in np.unique(gens):
            g = int(g)
            sel = ids[gens == g]
            if read:
                self._note_read(g, sel.shape[0])
            if self._available(g):
                continue
            if read and self._bulk(g, sel.shape[0]) and g > latest - self.mosaic_cache:
                sl = self.generation_slices[g]
                sel, targets[g] = np.arange(sl.start, sl.stop, dtype=np.int64), None
            elif read:
                targets[g] = self._missing(g, sel)
            miss = self._missing(g, sel)
            if miss.size:
                need[g] = miss
        if not need:
            return self._gather(ids, {})
        if self.trace_back and self._can_trace(targets):
            rep = self._trace_back(ids)
            for g, target in targets.items():
                sel = ids[gens == g]
                rows = _hap_rows(np.searchsorted(ids, sel)).reshape(-1)
                self._keep(g, target, {g: (sel, rep.take(rows))})
            return rep
        asked = {int(g) for g in np.unique(gens)}
        # walk back: every needed individual needs its parents, down to those at hand
        last_use: dict[int, int] = {}
        for g in range(max(need), 0, -1):
            if g not in need:
                continue
            par = np.unique(self._meiosis_parents(g, need[g] - self._starts[g]))
            pg = np.searchsorted(self._starts, par, side="right") - 1
            for gp in np.unique(pg):
                gp = int(gp)
                miss = self._missing(gp, par[pg == gp])
                if miss.size == 0:
                    continue
                need[gp] = np.union1d(need[gp], miss) if gp in need else miss
                last_use.setdefault(gp, g)   # walking down: the first consumer is the last
        # compose forward, oldest first, freeing ancestors as soon as they are used up
        built: dict = {}
        for g in sorted(need):
            ids_g = need[g]
            local = ids_g - self._starts[g]
            gam = _hap_rows(local).reshape(-1)
            t = self._meiosis_records(g, gam)
            mu = self._meiosis_mutations(g, gam)
            parents, pidx = self._parents_of(self._meiosis_parents(g, local), built)
            built[g] = (ids_g, self._compose(parents, pidx, t, mu))
            del parents, pidx, t, mu
            if g in targets:
                self._keep(g, targets[g], built)
            for gp in [h for h, u in last_use.items() if u == g]:
                if gp in targets or gp not in asked:   # asked rows not kept are still needed
                    del built[gp]
        return self._gather(ids, built)

    def _can_trace(self, targets: dict) -> bool:
        """Whether a request can be traced back (`_trace_back`): tick resolution, no mutated
        sites, and no generation to be composed and cached in full."""
        return (not self._site and not self.has_mutations
                and all(t is not None for t in targets.values()))

    def _trace_back(self, ids: np.ndarray) -> Mosaic:
        """Mosaics of sorted unique ``ids`` (rows ``2r, 2r+1``), traced back from each
        haplotype through the crossovers of its ancestors (`kernels.trace_fill`).

        Composing forward builds the mosaics of every ancestor of ``ids``, which for a deep
        pedigree is whole generations; tracing back follows only the pieces of genome that
        ``ids`` inherit, one generation at a time, oldest last, and stops at founders and at
        mosaics at hand (cached generations, kept individuals). Memory scales with the result.
        Same mosaics (both are the minimal mosaic of each haplotype).
        """
        n = ids.shape[0]
        p_off = np.arange(2 * n + 1, dtype=np.int64)
        lo = np.zeros(2 * n, dtype=np.uint32)
        h_dtype = np.int32 if 2 * self.n_individuals < (1 << 31) else np.int64
        holder = _hap_rows(ids).reshape(-1).astype(h_dtype, copy=False)
        e_i64, e_u32, e_i32 = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint32),
                               np.zeros(0, dtype=np.int32))
        top = int(np.searchsorted(self._starts, ids[-1], side="right") - 1)
        for g in range(top, -1, -1):
            s0 = int(self._starts[g])
            size = self._generation_size(g)
            h0, h1 = 2 * s0, 2 * (s0 + size)
            founders = g == 0
            amap, r_off, r_left, r_founder = e_i64, e_i64, e_u32, e_i32
            tab, sw = np.zeros((0, 4), dtype=np.int64), e_u32
            if not founders:
                mark = np.zeros(h1 - h0, dtype=np.uint8)
                _k.trace_mark(holder, h0, h1, mark)
                lh = np.flatnonzero(mark)
                if lh.shape[0] == 0:
                    continue
                rep = None
                if self._available(g):
                    rep = self._generation_mosaic(g)
                    amap = np.arange(size, dtype=np.int64)
                else:
                    kept = self._kept.get(g)
                    if kept is not None:
                        rep = kept[1]
                        amap = np.full(size, -1, dtype=np.int64)
                        amap[kept[0] - s0] = np.arange(kept[0].shape[0], dtype=np.int64)
                        lh = lh[amap[lh >> 1] < 0]
                if rep is not None:
                    r_off, r_left, r_founder = rep.offsets, rep.left, rep.founder
                if lh.shape[0]:
                    t = self._meiosis_records(g, lh)
                    li = lh >> 1
                    pat = (lh & 1).astype(bool)
                    p_id = np.empty(lh.shape[0], dtype=np.int64)
                    if (~pat).any():
                        p_id[~pat] = self._mother[g][li[~pat]]
                    if pat.any():
                        p_id[pat] = self._father[g][li[pat]]
                    # one row per holder: parent's first haplotype, first strand, switch range
                    tab = np.full((h1 - h0, 4), -1, dtype=np.int64)
                    tab[lh, 0] = 2 * p_id
                    tab[lh, 1] = t.start
                    tab[lh, 2] = t.offsets[:-1]
                    tab[lh, 3] = t.offsets[1:]
                    sw = t.switches
                del mark
            args = (p_off, lo, holder, np.int64(h0), np.int64(h1), founders, amap, r_off,
                    r_left, r_founder, tab, sw)
            p_off, lo, holder = _trace_step(args, 2 * n, exact=amap.shape[0] > 0)
            del args
        if holder.dtype == np.int32:
            f_out = -(holder + np.int32(1))
        else:
            f_out = (-(holder + 1)).astype(np.int32)
        return Mosaic(p_off, lo, f_out)

    def _parents_of(self, pog: np.ndarray, built: dict):
        """``(parents, pidx)`` for `_compose` from parent-of-gamete global ids: read in place
        when one generation's cached or just-built mosaics hold every parent, else gathered."""
        g_lo, g_hi = (int(x) for x in np.searchsorted(self._starts, [pog.min(), pog.max()],
                                                      side="right") - 1)
        if g_lo == g_hi:
            if self._available(g_lo):
                return self._generation_mosaic(g_lo), pog - self._starts[g_lo]
            if g_lo in built:
                b_ids, b_rep = built[g_lo]
                pos = np.minimum(np.searchsorted(b_ids, pog), b_ids.shape[0] - 1)
                if np.array_equal(b_ids[pos], pog):
                    return b_rep, pos
        upar, pidx = np.unique(pog, return_inverse=True)
        return self._gather(upar, built), pidx.reshape(-1)

    def _keep(self, g: int, target: np.ndarray | None, built: dict) -> None:
        """Store the requested mosaics of generation ``g`` just composed into ``built``: the
        whole generation into the cache (``target`` None), else ``target`` into the kept ones."""
        b_ids, b_rep = built[g]
        old = self._kept.get(g)
        if target is None:
            sl = self.generation_slices[g]
            every = np.arange(sl.start, sl.stop, dtype=np.int64)
            self._cache[g] = self._take_from([s for s in (old, built[g]) if s is not None], every)
            self._kept.pop(g, None)
            return
        if target.size == 0:
            return
        rep = (b_rep if target.shape[0] == b_ids.shape[0]
               else self._take(b_rep, _hap_rows(np.searchsorted(b_ids, target)).reshape(-1)))
        if old is None:
            self._kept[g] = (target, rep)
        else:
            every = np.union1d(old[0], target)
            self._kept[g] = (every, self._take_from([old, (target, rep)], every))

    # -- GenomeStore -------------------------------------------------------------------------

    def _check_mutations(self, mut, n_gametes: int) -> None:
        if self._site:
            raise ValueError("a site-resolution MosaicStore does not carry mutations; use "
                             "resolution='tick' (identical genotypes) or a DenseStore")
        super()._check_mutations(mut, n_gametes)

    def _add(self, g: int, pog: np.ndarray, t, mut: Mutations | None = None) -> None:
        eager = self.compose == "eager" or (self.compose == "auto" and self._hot)
        self._hot = False
        if isinstance(t, _ReplayRecord):
            t = t.full()                      # the records just drawn (held until stored)
        if isinstance(t, KeyedTransmission) and (eager or self._tracked is not None):
            t = self._keyed_full_draw(g, t, "composed eagerly" if eager else "tracked sites")
        if eager:
            if pog.size:
                g_lo, g_hi = np.searchsorted(self._starts, [pog.min(), pog.max()], side="right") - 1
            else:
                g_lo = g_hi = g - 1
            if g_lo == g_hi and self._available(int(g_lo)):
                parents = self._generation_mosaic(int(g_lo))
                pidx = pog - self._starts[g_lo]
            else:
                upar, pidx = np.unique(pog, return_inverse=True)
                parents = self._mosaics_for(upar, read=False)
                pidx = pidx.reshape(-1)
            self._cache[g] = self._compose(parents, pidx, t, mut)
        if self._tracked is not None:
            self._splice_tracked(g, pog, t, mut)

    def _keyed_full_draw(self, g: int, t: KeyedTransmission, why: str):
        """Every gamete's keyed record of new generation ``g`` (the fallback: no saving)."""
        if not self.keyed_full_draws:
            warnings.warn(
                f"MosaicStore(crossover_draw='keyed'): generation {g}'s crossovers are drawn in full "
                f"({why}). That generation's genomes are needed as soon as it is added (traits are "
                "evaluated on them, or they can feed back into mating, e.g. assortment on a genetic "
                "trait), so keyed mode cannot defer the drawing and saves no time or memory here. "
                "The records are the keyed ones and results are unchanged. Pass "
                "storage_options={'crossover_draw': 'stream'} to draw from the random stream "
                "instead (other genomes for the same seed); further generations are listed in "
                "keyed_full_draws without warning.", KeyedFullDraw, stacklevel=4)
        self.keyed_full_draws.append(g)
        return t.full()

    def _after_add(self, g: int) -> None:
        t = self._records[g]
        if isinstance(t, _ReplayRecord):
            t.release()
        for d in (self._cache, self._kept):
            for old in [h for h in d if h <= g - self.mosaic_cache]:
                del d[old]
        for old in [h for h in self._hcache if h <= g - TRACKED_GENERATIONS]:
            del self._hcache[old]

    def _prepare(self, ind: np.ndarray) -> list:
        # resolved when mosaics are first decoded (`_resolve`): reads of tracked sites need none
        return _Prep([], ind)

    def _resolve(self, prep: list, read: bool = True) -> list:
        """Fill a `_Prep` with ``(mosaic, hap_rows, out_rows)`` parts (once)."""
        if not isinstance(prep, _Prep) or prep.resolved:
            return prep
        ind = prep.ind
        prep.resolved = True
        if ind.size == 0:
            return prep
        gens = np.searchsorted(self._starts, ind, side="right") - 1
        missing = np.zeros(ind.shape[0], dtype=bool)
        for g in np.unique(gens):
            g = int(g)
            sel = np.flatnonzero(gens == g)
            if self._available(g):
                if read and g == self.n_generations - 1 and self.compose == "auto":
                    self._note_read(g, np.unique(ind[sel]).shape[0])
                local = ind[sel] - self._starts[g]
                prep.append((self._generation_mosaic(g), _hap_rows(local), sel))
            else:
                missing[sel] = True
        if missing.any():
            sel = np.flatnonzero(missing)
            uids, inv = np.unique(ind[sel], return_inverse=True)
            prep.append((self._mosaics_for(uids, read=read), _hap_rows(inv.reshape(-1)), sel))
        return prep

    def _decode(self, prep: list, n: int, sv: _Sites, what: str) -> np.ndarray:
        if self._tracked is not None and what != "origin" and isinstance(prep, _Prep):
            out = self._decode_tracked(prep.ind, n, sv, what)
            if out is not None:
                return out
        return self._decode_mosaics(prep, n, sv, what)

    def _prep_scratch(self, prep, sv: _Sites) -> tuple[np.ndarray, np.ndarray] | None:
        if not isinstance(prep, _Prep) or (not self.founders.packed and sv.is_range):
            return None
        if prep._scratch is None:
            k = self.founders.n_haplotypes
            prep._scratch = (np.zeros(k, dtype=np.uint8), np.full(k, -1, dtype=np.int32))
        return prep._scratch

    def _decode_mosaics(self, prep: list, n: int, sv: _Sites, what: str) -> np.ndarray:
        prep = self._resolve(prep)
        if self._site:
            return self._decode_labels(prep, n, sv, what)
        scratch = self._prep_scratch(prep, sv) if what != "origin" else None
        return _decode_parts(self.founders, prep, n, sv, what, self.founder_block_bytes,
                             self._ident_rows, scratch=scratch)

    def _decode_bed_into(self, prep: list, n: int, sv: _Sites, out: np.ndarray,
                         out_row0: int) -> None:
        """Decode genotypes directly into PLINK .bed bytes ``out[out_row0 : out_row0 + sv.m]``."""
        if self._tracked is not None and isinstance(prep, _Prep):
            x = self._decode_tracked(prep.ind, n, sv, "genotypes")
            if x is not None:
                _k.pack_dosages_bed(x, out, out_row0)
                return
        prep = self._resolve(prep)
        if (not self._site and len(prep) == 1 and not prep[0][0].has_flips
                and not hasattr(self.founders, "alleles_at_origin")):
            mos, rows, sel = prep[0]
            if isinstance(prep, _Prep):
                if prep._bed_inv is None:
                    inv = np.empty(n, dtype=np.int64)
                    inv[sel] = np.arange(sel.shape[0], dtype=np.int64)
                    prep._bed_inv = inv
                inv_rows = prep._bed_inv
            else:
                inv_rows = np.empty(n, dtype=np.int64)
                inv_rows[sel] = np.arange(sel.shape[0], dtype=np.int64)
            scratch = self._prep_scratch(prep, sv)
            _decode_bed_part(self.founders, mos, rows, inv_rows, sv, self.founder_block_bytes,
                             self._ident_rows, out, out_row0, scratch=scratch)
            return
        x = self._decode_mosaics(prep, n, sv, "genotypes")
        _k.pack_dosages_bed(x, out, out_row0)

    def _decode_labels(self, parts: list, n: int, sv: _Sites, what: str) -> np.ndarray:
        """`_decode` at site resolution: founder labels read at the sites, in blocks."""
        m = sv.m
        if what == "origin":
            out = np.empty((n, 2, m), dtype=np.int32)
        else:
            out = np.empty((n, m) if what == "genotypes" else (n, 2, m), dtype=np.uint8)
        if m == 0 or n == 0:
            return out
        fh = self.founders
        k = fh.n_haplotypes
        direct = not fh.packed and sv.is_range
        if what == "origin" or direct:
            width = DECODE_BLOCK
        else:
            width = min(DECODE_BLOCK, max(8, (self.founder_block_bytes // max(1, k)) // 8 * 8))
        f_all = fh.block(0, fh.n_sites) if direct and what != "origin" else None
        for c0, c1 in sv.blocks(width):
            if sv.is_range:
                cols = np.arange(sv.start + c0, sv.start + c1, dtype=np.int64)
            else:
                cols = np.ascontiguousarray(sv.idx[c0:c1])
            if what != "origin":
                if direct:
                    f_block, f_col0 = f_all, sv.start + c0
                elif sv.is_range:
                    f_block, f_col0 = _readonly_c(fh.block(sv.start + c0, sv.start + c1)), 0
                else:
                    f_block, f_col0 = _readonly_c(fh.take(cols)), 0
            for rep, rows, sel in parts:
                ident = rep is _IDENT
                L = self._no_labels if ident else rep
                if what == "origin":
                    _k.decode_labels_origin(L, ident, rows, sel, cols, out, c0)
                elif what == "genotypes":
                    _k.decode_labels_dosage(L, ident, rows, sel, cols, f_block, f_col0,
                                            self._ident_rows, out, c0)
                else:
                    _k.decode_labels_haplotypes(L, ident, rows, sel, cols, f_block, f_col0,
                                                self._ident_rows, out, c0)
        return out

    # -- tracked sites: haplotypes carried through meiosis as bits ---------------------------

    def track_sites(self, sites) -> None:
        """Carry the haplotypes at ``sites`` through each meiosis, as bits.

        For a caller that reads the same sites every generation (the trait engine reads the
        causal sites). The store then keeps both haplotypes of every individual of the latest
        `TRACKED_GENERATIONS` generations at the tracked sites, one bit per site (``n * m / 4``
        bytes per generation). A new generation's bits are its parents' bits spliced at the
        crossovers drawn in `add_generation`: no mosaic walk and no founder reads. `genotypes`,
        `haplotypes` and readers asked for tracked sites of those generations read the bits; any
        other request decodes mosaics as before. A generation is decoded once when it is first
        asked for (the founders, or the latest generations when tracking starts or changes).
        Outputs are identical with and without tracking.

        Parameters
        ----------
        sites : int array or None
            Site indices (any order, repeats allowed). Tracking another set drops the bits held
            for the previous one; None or an empty array stops tracking. Ignored when the
            store was built with ``site_cache=False``.
        """
        if not self.site_cache:
            return
        s = np.zeros(0, dtype=np.int64) if sites is None else np.unique(np.asarray(sites).reshape(-1))
        if s.size and s.dtype.kind not in "iu":
            raise TypeError("sites must hold integer site indices")
        s = s.astype(np.int64, copy=False)
        if s.size and (s[0] < 0 or s[-1] >= self.n_sites):
            raise IndexError(f"site index out of range [0, {self.n_sites})")
        if s.size == 0:
            self._tracked = self._tracked_ticks = None
            self._hcache = {}
            return
        if self._tracked is not None and np.array_equal(s, self._tracked):
            return
        s.setflags(write=False)
        self._tracked = s
        self._tracked_ticks = _readonly_c(self.map.ticks[s])
        # about 8 buckets per site: each switch of a meiosis is looked up once
        self._tracked_tindex = _tick_index(self._tracked_ticks, finer=3)
        self._hcache = {}

    @property
    def tracked_sites(self) -> np.ndarray | None:
        """Sorted site indices given to `track_sites` (None when nothing is tracked)."""
        return self._tracked

    @property
    def tracked_generations(self) -> list[int]:
        """Generations whose haplotypes at the tracked sites are currently held."""
        return sorted(self._hcache)

    def _tracked_words(self) -> int:
        return (int(self._tracked.shape[0]) + 63) >> 6

    def _tracked_haps(self, g: int) -> np.ndarray | None:
        """(n_g, 2, W) uint64 bits of generation ``g`` at the tracked sites, decoded now if
        ``g`` is among the latest `TRACKED_GENERATIONS` and not yet held; None if older."""
        H = self._hcache.get(g)
        if H is None and g >= self.n_generations - TRACKED_GENERATIONS:
            H = self._hcache[g] = self._build_tracked(g)
        return H

    def _build_tracked(self, g: int) -> np.ndarray:
        """Bits of generation ``g`` at the tracked sites, decoded in site blocks aligned to
        64-site words (so each founder tile is read once rather than once per individual chunk)."""
        sl = self.generation_slices[g]
        n = sl.stop - sl.start
        m = int(self._tracked.shape[0])
        H = np.zeros((n, 2, self._tracked_words()), dtype=np.uint64)
        if n == 0 or m == 0:
            return H
        # Aim for ~128 MB of unpacked (n, 2, site_step) uint8 alleles per block, aligned to
        # 64-site uint64 words (and to founder decode_width when it fits the budget).
        words_per_block = max(1, 2**27 // max(1, 2 * n * 64))
        dw = getattr(self.founders, "decode_width", None)
        if dw and dw >= 64 and dw % 64 == 0:
            w_tile = dw // 64
            if words_per_block >= w_tile:
                words_per_block = (words_per_block // w_tile) * w_tile
        site_step = words_per_block * 64
        if g == 0:
            rows = (None if 2 * n == self.founders.n_haplotypes
                    else np.arange(2 * n, dtype=np.int64))
            for s0 in range(0, m, site_step):
                s1 = min(m, s0 + site_step)
                w0, w1 = s0 >> 6, (s1 + 63) >> 6
                X = self.founders.take(self._tracked[s0:s1], rows).reshape(n, 2, s1 - s0)
                _k.pack_haplotype_words(np.ascontiguousarray(X), H[:, :, w0:w1])
            return H
        rep = None
        if not self._available(g):
            # composed once for all blocks; not a read (it is not kept, and not noted for auto)
            rep = self._mosaics_for(np.arange(sl.start, sl.stop, dtype=np.int64), read=False)
        src = self._generation_mosaic(g) if rep is None else rep
        local = np.arange(n, dtype=np.int64)
        prep = _Prep([(src, _hap_rows(local), local)], None)
        prep.resolved = True
        for s0 in range(0, m, site_step):
            s1 = min(m, s0 + site_step)
            w0, w1 = s0 >> 6, (s1 + 63) >> 6
            sv = _Sites(self.map, self._tracked[s0:s1])
            X = self._decode_mosaics(prep, n, sv, "haplotypes")
            _k.pack_haplotype_words(np.ascontiguousarray(X), H[:, :, w0:w1])
        return H

    def _splice_tracked(self, g: int, pog: np.ndarray, t, mut: Mutations | None = None) -> None:
        """Bits of new generation ``g`` from its parents' bits, if every parent's are held."""
        n = pog.shape[0] // 2
        W = self._tracked_words()
        out = np.zeros((n, 2, W), dtype=np.uint64)
        if n:
            g_lo, g_hi = np.searchsorted(self._starts, [pog.min(), pog.max()], side="right") - 1
            if g_lo == g_hi:
                P = self._hcache.get(int(g_lo))
                if P is None:
                    return
                pidx = pog - self._starts[g_lo]
            else:
                upar, pidx = np.unique(pog, return_inverse=True)
                pidx = pidx.reshape(-1)
                gens = np.searchsorted(self._starts, upar, side="right") - 1
                pieces = []
                for gp in np.unique(gens):
                    Hp = self._hcache.get(int(gp))
                    if Hp is None:
                        return
                    pieces.append(Hp[upar[gens == gp] - self._starts[gp]])
                P = np.concatenate(pieces)
            pidx = np.ascontiguousarray(pidx, dtype=np.int64)
            if self._site:
                _k.splice_site_words(P, pidx, t.strand_bits, self._tracked, out)
            else:
                tix, tsh = self._tracked_tindex
                _k.splice_linked_words(P, pidx, t.start, t.offsets, t.switches,
                                       self._tracked_ticks, tix, tsh, out)
            if mut is not None and mut.n_mutations:
                _flip_tracked_bits(out, mut, self._tracked)
        self._hcache[g] = out

    def _decode_tracked(self, ind: np.ndarray, n: int, sv: _Sites, what: str) -> np.ndarray | None:
        """`_decode` from the tracked bits, or None when the sites are not all tracked or an
        individual's generation is not held."""
        T = self._tracked
        m = sv.m
        if m == 0 or n == 0 or (sv.is_range and m > T.shape[0]):
            return None
        idx = np.arange(sv.start, sv.stop, dtype=np.int64) if sv.is_range else sv.idx
        pos = np.searchsorted(T, idx)
        if pos[-1] >= T.shape[0] or not np.array_equal(T[pos], idx):
            return None
        gens = np.searchsorted(self._starts, ind, side="right") - 1
        held = []
        for g in np.unique(gens):
            H = self._tracked_haps(int(g))
            if H is None:
                return None
            held.append((int(g), H))
        dosage = what == "genotypes"
        out = np.empty((n, m) if dosage else (n, 2, m), dtype=np.uint8)
        kern = _k.unpack_dosage_words if dosage else _k.unpack_haplotype_words
        for g, H in held:
            sel = np.flatnonzero(gens == g) if len(held) > 1 else np.arange(n, dtype=np.int64)
            kern(H, ind[sel] - self._starts[g], sel, pos, out)
        return out

    # -- exact IBD (genome/ibd.py; IBD since the founders) -----------------------------------

    def ibd_segments(self, i: int, j: int):
        """IBD segments between individuals ``i`` and ``j`` (global indices): `ibd.IBDSegments`."""
        from .ibd import ibd_segments

        ind = self._as_individuals(np.array([i, j]))
        return ibd_segments(self.map, self.ibd_mosaics(ind), 0, 1)

    def ibd_sharing(self, i, j=None):
        """IBD0/1/2 proportions, realized kinship and shared cM of pairs ``(i[k], j[k])`` of
        global indices (or ``i`` of shape (k, 2) and ``j=None``): `ibd.IBDSharing`."""
        from .ibd import ibd_sharing

        pairs = np.asarray(i) if j is None else np.column_stack(np.broadcast_arrays(i, j))
        pairs = self._as_individuals(pairs.reshape(-1)).reshape(-1, 2)
        uids, inv = np.unique(pairs, return_inverse=True)
        return ibd_sharing(self.map, self.ibd_mosaics(uids), inv.reshape(-1, 2), labels=uids)

    def ibd_kinship(self, individuals, *, dense: bool = False, dtype=np.float64,
                    chunk_overlaps: int = 4_000_000):
        """Realized kinship matrix (CSR by default, or dense ``(n, n)`` when ``dense=True``;
        rows in the order of ``individuals``), visiting only pairs that share a founder
        haplotype: `ibd.ibd_kinship`."""
        from .ibd import ibd_kinship

        ind = self._as_individuals(individuals)
        if np.unique(ind).shape[0] != ind.shape[0]:
            raise ValueError("individuals must be distinct")
        return ibd_kinship(self.map, self.ibd_mosaics(ind), dense=dense, dtype=dtype,
                           chunk_overlaps=chunk_overlaps)

    def retain(self, generations) -> None:
        """Drop cached mosaics (and tracked-site bits) outside ``generations``; records are kept,
        so all stay decodable."""
        keep = self._resolve_generations(generations)
        for d in (self._cache, self._kept):
            for g in [h for h in d if h not in keep]:
                del d[g]
        for g in [h for h in self._hcache if h not in keep]:
            del self._hcache[g]

    def has_genotypes(self, individuals) -> bool:
        self._as_individuals(individuals)
        return True


# ---------------------------------------------------------------------------------------------
# Dense store
# ---------------------------------------------------------------------------------------------

class DenseStore(GenomeStore):
    """Genome store holding ``(n, 2, M)`` uint8 haplotypes per generation.

    For unlinked maps (where a mosaic compresses nothing) and as the oracle of `MosaicStore`.

    Parameters
    ----------
    map : GenomeMap (linked or unlinked)
    founders : FounderHaplotypes
    keep_last : int or None
        After each `add_generation`, free the arrays of all but the latest ``keep_last``
        generations (default 2: parents stay available). ``None`` keeps everything. On an
        unlinked map the dropped generations' records go too (they are bit matrices of
        ``n * M / 4`` bytes); linked records are small and always kept.
    track_origin : bool
        Also carry ``(n, 2, M)`` int32 founder haplotype ids, enabling `origin`.
    """

    def __init__(self, map: GenomeMap, founders: FounderHaplotypes, keep_last: int | None = 2,
                 track_origin: bool = False) -> None:
        super().__init__(map, founders)
        if keep_last is not None:
            keep_last = int(keep_last)
            if keep_last < 1:
                raise ValueError("keep_last must be at least 1 (or None)")
        self.keep_last = keep_last
        self.track_origin = bool(track_origin)
        k, m = founders.n_haplotypes, map.n_sites
        h0 = np.array(founders.block(0, m), dtype=np.uint8, order="C").reshape(k // 2, 2, m)
        self._haps: list[np.ndarray | None] = [h0]
        self._origin: list[np.ndarray | None] | None = None
        if self.track_origin:
            o0 = np.empty((k // 2, 2, m), dtype=np.int32)
            o0[...] = np.arange(k, dtype=np.int32).reshape(k // 2, 2, 1)
            self._origin = [o0]

    def _available(self, g: int) -> bool:
        return self._haps[g] is not None

    def _parent_arrays(self, pog: np.ndarray, src: list) -> tuple[np.ndarray, np.ndarray]:
        g_lo, g_hi = np.searchsorted(self._starts, [pog.min(), pog.max()], side="right") - 1
        if g_lo == g_hi:
            if src[g_lo] is None:
                raise ValueError(f"generation {g_lo} was dropped; its offspring cannot be made")
            return src[g_lo], pog - self._starts[g_lo]
        upar, pidx = np.unique(pog, return_inverse=True)
        gens = np.searchsorted(self._starts, upar, side="right") - 1
        pieces = []
        for g in np.unique(gens):
            if src[g] is None:
                raise ValueError(f"generation {g} was dropped; its offspring cannot be made")
            pieces.append(src[g][upar[gens == g] - self._starts[g]])
        return np.concatenate(pieces), pidx.reshape(-1)

    def _add(self, g: int, pog: np.ndarray, t, mut: Mutations | None = None) -> None:
        n, m = pog.shape[0] // 2, self.n_sites
        sources = [self._haps] + ([self._origin] if self.track_origin else [])
        results = []
        for src, dtype in zip(sources, (np.uint8, np.int32)):
            out = np.empty((n, 2, m), dtype=dtype)
            if n:
                par, pidx = self._parent_arrays(pog, src)
                if self.map.unlinked:
                    _k.dense_apply_unlinked(par, pidx, t.strand_bits, out)
                else:
                    _k.dense_apply_linked(par, pidx, t.start, t.offsets, t.switches,
                                          self.map.ticks, out)
            results.append(out)
        if mut is not None and mut.n_mutations:
            # alleles flip; founder ids (origin) do not
            results[0].reshape(2 * n, m)[mut.gamete_of(), mut.sites.astype(np.int64)] ^= 1
        self._haps.append(results[0])
        if self.track_origin:
            self._origin.append(results[1])

    def _after_add(self, g: int) -> None:
        if self.keep_last is not None:
            self._drop(set(range(max(0, g + 1 - self.keep_last), g + 1)))

    def _drop(self, keep: set[int]) -> None:
        for g in range(self.n_generations):
            if g not in keep:
                self._haps[g] = None
                if self._origin is not None:
                    self._origin[g] = None
                if self.map.unlinked:
                    # strand bit matrices are an eighth of a generation's arrays: drop them too
                    self._records[g] = None

    def _prepare(self, ind: np.ndarray) -> list:
        parts = []
        if ind.size == 0:
            return parts
        gens = np.searchsorted(self._starts, ind, side="right") - 1
        for g in np.unique(gens):
            g = int(g)
            if not self._available(g):
                raise ValueError(f"generation {g} was dropped by retain; its genotypes are gone")
            sel = np.flatnonzero(gens == g)
            parts.append((g, ind[sel] - self._starts[g], sel))
        return parts

    def _decode(self, prep: list, n: int, sv: _Sites, what: str) -> np.ndarray:
        if what == "origin":
            if not self.track_origin:
                raise ValueError("this DenseStore was built without track_origin=True")
            src, dtype, shape = self._origin, np.int32, (n, 2, sv.m)
        else:
            src, dtype = self._haps, np.uint8
            shape = (n, sv.m) if what == "genotypes" else (n, 2, sv.m)
        out = np.empty(shape, dtype=dtype)
        for g, local, sel in prep:
            arr = src[g]
            if sv.is_range:
                block = arr[local, :, sv.start:sv.stop]
            else:
                block = arr[local[:, None, None], np.arange(2)[None, :, None],
                            sv.idx[None, None, :]]
            if what == "genotypes":
                out[sel] = block[:, 0] + block[:, 1]
            else:
                out[sel] = block
        return out

    def retain(self, generations) -> None:
        """Free the arrays of every generation not in ``generations`` (irreversible)."""
        self._drop(self._resolve_generations(generations))

    @classmethod
    def from_arrays(cls, map: GenomeMap, founders: FounderHaplotypes, mother: list, father: list,
                    haplotypes: list, records: list, origin: list | None = None,
                    mutations: list | None = None, **options) -> "DenseStore":
        """Rebuild a store from its per-generation arrays (used by `io.load_population`).

        A dense store cannot be rebuilt by replaying `add_generation`: on an unlinked map it
        drops the records of the generations it frees. Every list has one entry per generation,
        index 0 being the founders.

        Parameters
        ----------
        map, founders : as for the constructor
        mother, father : list of (n_g,) int64
            Global indices of each generation's parents (entry 0 is ignored).
        haplotypes : list of (n_g, 2, M) uint8 or None
            Each generation's alleles, None where they were dropped.
        records : list of Transmission, UnlinkedTransmission or None
            Each generation's transmission record (entry 0 is ignored), None where dropped.
        origin : list of (n_g, 2, M) int32 or None, optional
            Founder haplotype ids, with ``track_origin=True``.
        mutations : list of Mutations or None, optional
            Each generation's de novo mutations (kept as records: ``haplotypes`` already
            carry them).
        **options
            ``keep_last``, ``track_origin``: as for the constructor (they govern later
            generations; the given arrays are taken as they are).
        """
        store = cls(map, founders, **options)
        n_gen = len(haplotypes)
        if not (len(mother) == len(father) == len(records) == n_gen):
            raise ValueError("mother, father, haplotypes and records need one entry per generation")
        if store.track_origin and (origin is None or len(origin) != n_gen):
            raise ValueError("track_origin=True needs one origin entry per generation")
        if mutations is not None and len(mutations) != n_gen:
            raise ValueError("mutations needs one entry per generation")
        n0 = founders.n_haplotypes // 2
        store._haps = []
        store._origin = [] if store.track_origin else None
        start = n0
        for g in range(n_gen):
            n = n0 if g == 0 else int(np.asarray(mother[g]).shape[0])
            if g:
                m_g = store._as_individuals(mother[g])   # indices of earlier generations only
                f_g = store._as_individuals(father[g])
                if f_g.shape != (n,):
                    raise ValueError(f"generation {g}: mother and father must have the same length")
                t = records[g]
                if t is not None:
                    store._check_transmission(t, 2 * n)
                store.generation_slices.append(slice(start, start + n))
                store._starts = np.append(store._starts, start)
                for arr, lst in ((m_g, store._mother), (f_g, store._father)):
                    a = arr.copy()
                    a.setflags(write=False)
                    lst.append(a)
                store._records.append(t)
                mu = None if mutations is None else mutations[g]
                if mu is not None:
                    store._check_mutations(mu, 2 * n)
                store._mutations.append(mu)
                start += n
            for src, dst, dtype in ((haplotypes, store._haps, np.uint8),
                                    (origin, store._origin, np.int32)):
                if dst is None:
                    continue
                a = src[g]
                if a is not None:
                    a = np.ascontiguousarray(a, dtype=dtype)
                    if a.shape != (n, 2, store.n_sites):
                        raise ValueError(f"generation {g}: arrays must have shape "
                                         f"({n}, 2, {store.n_sites}), got {a.shape}")
                dst.append(a)
        return store

    def has_genotypes(self, individuals) -> bool:
        ind = self._as_individuals(individuals)
        gens = np.searchsorted(self._starts, ind, side="right") - 1
        return all(self._available(int(g)) for g in np.unique(gens))


def make_store(map: GenomeMap, founders: FounderHaplotypes, kind: str = "auto",
               **options) -> GenomeStore:
    """Build a genome store: ``kind`` is 'auto' (mosaic if linked, dense if unlinked), 'mosaic'
    or 'dense'; ``options`` go to the store's constructor."""
    if kind == "auto":
        kind = "dense" if map.unlinked else "mosaic"
    if kind == "mosaic":
        return MosaicStore(map, founders, **options)
    if kind == "dense":
        return DenseStore(map, founders, **options)
    raise ValueError("kind must be 'auto', 'mosaic' or 'dense'")
