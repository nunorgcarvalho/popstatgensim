"""Founder haplotypes read from tree sequences (the long time scale's founder store).

`TreeSequenceHaplotypes` is the `FounderHaplotypes` of founders that are the samples of one tree
sequence per chromosome (`founders.Coalescent`, `founders.TreeSequence`; design note
``deep_time_design.md`` section 5.2). Nothing dense over all sites is built: tskit decodes a site
for every sample at once, so the read unit is a **tile** of consecutive sites decoded for all
founders and kept bit-packed, ``(K, tile_width / 8)`` bytes, in a cache bounded in bytes (least
recently used tile evicted first). A read of some rows at some sites (`block`, `take`) decodes the
tiles it touches that are not cached and unpacks the rows it needs. When the whole packed matrix
fits the bound, a run that reads every site keeps it all after one pass, as the bulk keep of the
on-demand founders does (`founders.lazy`).

The tree sequences themselves are held by `ChromosomeSource` objects that load a chromosome's
tree sequence when a tile on it is decoded and may drop it again (a bound in bytes over the
loaded ones), so the founders of a whole genome need memory for one or a few chromosomes'
genealogies at a time, plus the tile cache.

Allele 1 is the derived allele of a binary mutation model: a site's genotype is the index of the
sample's state in ``("0", "1")`` (`tskit.Variant` with those alleles; isolated samples read as
the ancestral state). The realized frequency of allele 1 at every selected site is counted once,
from the genealogy (`site_counts`), when the store is built; it is the founders' ``p0`` (D-0144).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..genome.founders import FounderHaplotypes, _as_index

__all__ = ["TreeSequenceHaplotypes", "ChromosomeSource", "site_counts", "tile_width"]

#: Default bound on the cache of decoded tiles (packed bits).
CACHE_BYTES = 2**30
#: Default bound on the tree sequences held in memory at a time (their tables' bytes). One
#: chromosome is always kept, whatever its size.
TS_BYTES = 2**32
#: Target bytes of one packed tile (sets the tile width for a number of haplotypes).
_TILE_BYTES = 2**25
#: Bounds of the tile width (sites; multiples of 8).
_MIN_TILE, _MAX_TILE = 64, 4096


def tile_width(n_haplotypes: int) -> int:
    """Sites per tile for ``n_haplotypes`` founders: a power of two in [64, 4096] whose packed
    tile is at most about 32 MiB (4,096 sites up to 65,536 haplotypes, 64 from 4 million)."""
    w = _MAX_TILE
    while w > _MIN_TILE and int(n_haplotypes) * (w // 8) > _TILE_BYTES:
        w //= 2
    return w


def site_counts(ts, samples: np.ndarray) -> np.ndarray:
    """Number of ``samples`` (node ids) carrying a derived allele at every site of ``ts``: (S,)
    int64, counted from the genealogy without decoding genotypes. With a binary mutation model
    the derived allele is ``"1"`` (a mutation back to ``"0"`` restores the ancestral state)."""
    if ts.num_sites == 0:
        return np.zeros(0, dtype=np.int64)
    samples = np.asarray(samples, dtype=np.int32)
    # tskit's sample_count_stat builds this weight matrix with a Python membership test per
    # sample (quadratic in the samples: 13 s of chr22's 15 s at 200,000 haplotypes, 88 s at 600,000);
    # the same weights, its same checks, built vectorized, then the same general_stat call
    all_samples = ts.samples()
    if samples.shape[0] == 0:
        raise ValueError("Elements of sample_sets cannot be empty.")
    if np.unique(samples).shape[0] != samples.shape[0]:
        raise ValueError("Elements of sample_sets must be lists without repeated elements.")
    member = np.isin(all_samples, samples)
    if int(member.sum()) != samples.shape[0]:
        raise ValueError("Not all elements of sample_sets are samples.")
    W = member.astype(np.float64)[:, None]
    c = ts.general_stat(W, lambda x: x, 1, windows="sites", mode="site", polarised=True,
                        span_normalise=False, strict=False)
    return np.rint(c[:, 0]).astype(np.int64)


@dataclass
class ChromosomeSource:
    """One chromosome's tree sequence and the sites of it the founders use.

    Attributes
    ----------
    name : str
        The chromosome's name (e.g. ``"22"``).
    site_ids : (m,) int64
        Ids of the tree sequence's sites that are the founders' sites on this chromosome,
        increasing.
    load : callable () -> tskit.TreeSequence
        Returns the tree sequence (from a file, a cache or memory).
    ts : tskit.TreeSequence or None
        The tree sequence when loaded.
    """

    name: str
    site_ids: np.ndarray
    load: Callable[[], object]
    ts: object | None = field(default=None, repr=False)

    def get(self):
        if self.ts is None:
            self.ts = self.load()
        return self.ts

    @property
    def loaded_bytes(self) -> int:
        return 0 if self.ts is None else int(self.ts.nbytes)


class TreeSequenceHaplotypes(FounderHaplotypes):
    """`FounderHaplotypes` decoded from tree sequences on demand (see the module docstring).

    Parameters
    ----------
    chromosomes : list of ChromosomeSource
        In the map's chromosome order; the founders' sites are their ``site_ids`` in turn.
    samples : (K,) int array
        Tree-sequence node ids of the founder haplotypes: row ``r`` is node ``samples[r]`` on
        every chromosome (rows ``2 i`` and ``2 i + 1`` are founder ``i``).
    counts : (M,) int64
        Allele-1 counts over the ``K`` rows at every site (`site_counts`), for `allele_freq`.
    cache_bytes : int
        Bound on the tile cache (packed bits); 0 keeps no tile.
    ts_bytes : int
        Bound on the tree sequences kept loaded (least recently used dropped first; the one in
        use is always kept). Sources whose ``load`` cannot reload must be kept: pass a large
        bound for those.
    tile : int, optional
        Sites per tile (a multiple of 8); default `tile_width` of the number of haplotypes.
    """

    def __init__(self, chromosomes: list[ChromosomeSource], samples, counts,
                 cache_bytes: int = CACHE_BYTES, ts_bytes: int = TS_BYTES,
                 tile: int | None = None) -> None:
        self._chroms = list(chromosomes)
        self._samples = np.ascontiguousarray(samples, dtype=np.int32)
        sizes = np.array([c.site_ids.shape[0] for c in self._chroms], dtype=np.int64)
        self._offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self._n_haps = int(self._samples.shape[0])
        self._n_sites = int(self._offsets[-1])
        if self._n_haps < 2 or self._n_haps % 2:
            raise ValueError("need an even number (>= 2) of founder haplotypes")
        if self._n_sites < 1:
            raise ValueError("the founders have no sites")
        self._counts = np.ascontiguousarray(counts, dtype=np.int64)
        if self._counts.shape != (self._n_sites,):
            raise ValueError(f"counts must have shape ({self._n_sites},)")
        self._bits = None
        self._alleles = None
        self.cache_bytes = int(cache_bytes)
        self.ts_bytes = int(ts_bytes)
        self._tile = tile_width(self._n_haps) if tile is None else int(tile)
        if self._tile < 8 or self._tile % 8:
            raise ValueError(f"tile must be a positive multiple of 8, got {self._tile}")
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cached = 0
        self._loaded: OrderedDict[int, None] = OrderedDict(
            (k, None) for k, c in enumerate(self._chroms) if c.ts is not None)
        self._variants: dict[int, object] = {}
        #: Tiles decoded so far (a tile decoded twice counts twice).
        self.tiles_decoded = 0
        #: Sites per window that mosaic decoders read at a time (`genome.store`): one tile.
        self.decode_width = self._tile

    # -- shape ------------------------------------------------------------------------------

    @property
    def packed(self) -> bool:
        return True

    @property
    def lazy(self) -> bool:
        """Always True: alleles are decoded on demand."""
        return True

    @property
    def tile_width(self) -> int:
        """Sites per tile (the decode and cache unit)."""
        return self._tile

    @property
    def n_tiles(self) -> int:
        return (self._n_sites + self._tile - 1) // self._tile

    @property
    def chromosomes(self) -> list[ChromosomeSource]:
        return list(self._chroms)

    @property
    def samples(self) -> np.ndarray:
        """Node id of every founder haplotype row."""
        return self._samples

    @property
    def nbytes(self) -> int:
        """Bytes held: the tile cache, the counts and the loaded tree sequences."""
        return int(self._cached + self._counts.nbytes + self._samples.nbytes
                   + sum(c.loaded_bytes for c in self._chroms))

    @property
    def cached_bytes(self) -> int:
        return int(self._cached)

    @property
    def bulk(self) -> bool:
        """Whether every tile is in the cache."""
        return len(self._cache) == self.n_tiles

    def clear_cache(self) -> None:
        """Drop every cached tile (the tree sequences stay loaded)."""
        self._cache.clear()
        self._cached = 0

    def site_location(self, sites=None) -> tuple[np.ndarray, np.ndarray]:
        """(chromosome index, tree-sequence site id) of the founders' ``sites`` (default all)."""
        idx = (np.arange(self._n_sites, dtype=np.int64) if sites is None
               else _as_index(sites, self._n_sites, "sites"))
        c = np.searchsorted(self._offsets, idx, side="right") - 1
        sid = np.empty(idx.shape[0], dtype=np.int64)
        for k in np.unique(c):
            sel = c == k
            sid[sel] = self._chroms[k].site_ids[idx[sel] - self._offsets[k]]
        return c, sid

    # -- decoding ---------------------------------------------------------------------------

    def _ts(self, k: int):
        """Chromosome ``k``'s tree sequence, loaded (others dropped beyond ``ts_bytes``)."""
        src = self._chroms[k]
        ts = src.get()
        self._loaded[k] = None
        self._loaded.move_to_end(k)
        while len(self._loaded) > 1:
            total = sum(self._chroms[j].loaded_bytes for j in self._loaded)
            if total <= self.ts_bytes:
                break
            j = next(iter(self._loaded))
            del self._loaded[j]
            self._chroms[j].ts = None
            self._variants.pop(j, None)
        return ts

    def _variant(self, k: int):
        import tskit

        ts = self._ts(k)
        v = self._variants.get(k)
        if v is None:
            v = self._variants[k] = tskit.Variant(ts, samples=self._samples, alleles=("0", "1"),
                                                  isolated_as_missing=False)
        return v

    def _decode(self, a: int, b: int) -> np.ndarray:
        """Packed alleles of every row at sites ``a:b`` (``a`` a multiple of 8): (K, ceil(w/8)).

        Each site is decoded for every haplotype and packed into one row of a site-major
        bit matrix (`kernels.pack_site`), which is then bit-transposed to haplotype rows
        (`kernels.transpose_tile`): the bits of ``np.packbits``, without an unpacked
        temporary."""
        from . import kernels as K

        k_rows = self._n_haps
        w = b - a
        P = np.zeros(((w + 7) // 8 * 8, (k_rows + 7) // 8), dtype=np.uint8)
        c = np.searchsorted(self._offsets, np.arange(a, b), side="right") - 1
        j = 0
        while j < w:                     # one run of sites per chromosome the tile spans
            k = int(c[j])
            e = j + int(np.searchsorted(c[j:], k, side="right"))
            v = self._variant(k)
            ids = self._chroms[k].site_ids[a + j - self._offsets[k]:a + e - self._offsets[k]]
            for i, sid in enumerate(ids.tolist()):
                v.decode(sid)
                K.pack_site(v.genotypes, P[j + i])
            j = e
        out = np.empty((k_rows, P.shape[0] // 8), dtype=np.uint8)
        K.transpose_tile(P, k_rows, out)
        self.tiles_decoded += 1
        return out

    def _tile_bits(self, t: int) -> np.ndarray:
        """Packed tile ``t`` (K, tile_width / 8), from the cache or decoded."""
        bits = self._cache.get(t)
        if bits is not None:
            self._cache.move_to_end(t)
            return bits
        a = t * self._tile
        bits = self._decode(a, min(self._n_sites, a + self._tile))
        if bits.nbytes <= self.cache_bytes:
            self._cache[t] = bits
            self._cached += bits.nbytes
            while self._cached > self.cache_bytes and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cached -= old.nbytes
        return bits

    # -- reads ------------------------------------------------------------------------------

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        """Alleles at sites ``start:stop`` as (K, stop-start) uint8 (rows ``rows`` if given)."""
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        k = self._n_haps if rows is None else rows.shape[0]
        out = np.empty((k, stop - start), dtype=np.uint8)
        if stop == start or k == 0:
            return out
        W = self._tile
        for t in range(start // W, (stop - 1) // W + 1):
            a = max(start, t * W)
            b = min(stop, (t + 1) * W)
            bits = self._tile_bits(t)
            lo = a - t * W
            b0, b1 = lo >> 3, (b - t * W + 7) >> 3
            src = bits[:, b0:b1] if rows is None else bits[rows, b0:b1]
            u = np.unpackbits(src, axis=1, count=b - t * W - 8 * b0)
            out[:, a - start:b - start] = u[:, lo - 8 * b0:]
        return out

    def take(self, sites, rows=None) -> np.ndarray:
        """Alleles at the given sites as (K, len(sites)) uint8 (rows ``rows`` if given)."""
        sites = _as_index(sites, self._n_sites, "sites")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        k = self._n_haps if rows is None else rows.shape[0]
        out = np.empty((k, sites.shape[0]), dtype=np.uint8)
        if sites.shape[0] == 0 or k == 0:
            return out
        W = self._tile
        tiles = sites // W
        for t in np.unique(tiles).tolist():
            sel = np.flatnonzero(tiles == t)
            bits = self._tile_bits(int(t))
            j = sites[sel] - t * W
            src = bits[:, j >> 3] if rows is None else bits[np.ix_(rows, j >> 3)]
            out[:, sel] = (src >> (7 - (j & 7)).astype(np.uint8)) & np.uint8(1)
        return out

    def allele_freq(self, sites=None) -> np.ndarray:
        """Realized frequency of allele 1 over the ``K`` founder haplotypes (from the counts
        taken when the store was built; nothing is decoded)."""
        if sites is None:
            return self._counts / self._n_haps
        sites = _as_index(sites, self._n_sites, "sites")
        return self._counts[sites] / self._n_haps

    def materialize(self, packed: bool | None = None) -> FounderHaplotypes:
        """The same alleles in an eager `FounderHaplotypes` (decodes every tile)."""
        k, m = self._n_haps, self._n_sites
        if packed is False:
            return FounderHaplotypes(self.block(0, m), packed=False)
        bits = np.empty((k, (m + 7) // 8), dtype=np.uint8)
        W = self._tile
        for t in range(self.n_tiles):
            tb = self._tile_bits(t)
            bits[:, t * W // 8:t * W // 8 + tb.shape[1]] = tb
        return FounderHaplotypes.from_packed(bits, m, copy=False)

    def __repr__(self) -> str:
        return (f"TreeSequenceHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, "
                f"chromosomes={len(self._chroms)}, tile={self._tile}, "
                f"cached={self._cached} B)")
