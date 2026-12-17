"""Streaming genotype views of a cohort (design section 10).

A `GenotypeView` is a lazy ``(n, m)`` genotype matrix: a set of individuals and a set of sites of
a `GenomeStore`. Nothing is decoded at construction. Every analysis (GRM, GWAS, LD, PCA) walks the
view in blocks of sites, so memory is ``O(n * block)`` plus the analysis' own output; only
`GenotypeView.dosages` materializes a matrix.

Conventions
-----------
* The dosage counts allele 1, named ``"A"`` (the other allele is ``"C"``).
* The standardized matrix is ``Z[i, j] = (x_ij - 2 p_j) / sqrt(2 p_j (1 - p_j))`` with ``p_j`` the
  in-sample frequency of allele ``"A"`` (`GenotypeView.freq`); monomorphic columns are 0.
* Positions: ``individuals`` and ``sites`` hold *global* indices (into the population and the
  `GenomeMap`). The ``sites=`` / ``individuals=`` arguments of `GenotypeView.dosages` and
  `GenotypeView.subset`, and the site slices yielded by `GenotypeView.blocks`, are *positions in
  the view* (``0..m-1`` and ``0..n-1``); ``view.sites[pos]`` maps them to global indices.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from ..genome.map import GenomeMap
from ..genome.store import GenomeStore, GenotypeReader

__all__ = ["GenotypeView", "default_block_size", "BLOCK_BYTES", "as_view", "unpack_bed"]

#: Target size in bytes of one decoded floating-point block (see `default_block_size`).
BLOCK_BYTES = 2**27
#: Bounds on the default block width in sites.
MIN_BLOCK, MAX_BLOCK = 64, 8192


def default_block_size(n: int, itemsize: int = 4) -> int:
    """Default number of sites per block for ``n`` individuals.

    The width that makes one ``(n, w)`` block of ``itemsize``-byte floats about `BLOCK_BYTES`
    (128 MiB), clipped to ``[MIN_BLOCK, MAX_BLOCK]`` = ``[64, 8192]`` sites. At ``n = 10^4``
    float32 this is 3276 sites, at ``n = 10^5`` 327 sites: wide enough that the per-block BLAS
    calls run near peak, small enough that a block plus its uint8 decode stays a small fraction
    of a node's memory.
    """
    w = BLOCK_BYTES // max(1, int(n) * int(itemsize))
    return int(min(MAX_BLOCK, max(MIN_BLOCK, w)))


def _as_sorted_sites(sites, n_sites: int) -> np.ndarray:
    if sites is None:
        return np.arange(n_sites, dtype=np.int64)
    if isinstance(sites, slice):
        return np.arange(n_sites, dtype=np.int64)[sites]
    idx = np.asarray(sites)
    if idx.ndim != 1:
        raise ValueError("sites must be None, a slice or a 1-D array of site indices")
    if idx.dtype == bool:
        if idx.shape[0] != n_sites:
            raise ValueError("a boolean site mask must have one entry per site")
        return np.flatnonzero(idx).astype(np.int64)
    if idx.size and idx.dtype.kind not in "iu":
        raise TypeError("sites must hold integers")
    idx = idx.astype(np.int64, copy=False)
    if idx.size and (np.any(np.diff(idx) <= 0) or idx[0] < 0 or idx[-1] >= n_sites):
        raise ValueError(f"sites must be strictly increasing indices in [0, {n_sites})")
    return idx


def _positions(which, size: int, what: str) -> np.ndarray:
    """Positions ``0..size-1`` selected by ``which`` (None, slice, bool mask or int array)."""
    if which is None:
        return np.arange(size, dtype=np.int64)
    if isinstance(which, slice):
        return np.arange(size, dtype=np.int64)[which]
    a = np.asarray(which)
    if a.ndim != 1:
        raise ValueError(f"{what} must be 1-D")
    if a.dtype == bool:
        if a.shape[0] != size:
            raise ValueError(f"a boolean {what} mask must have {size} entries")
        return np.flatnonzero(a).astype(np.int64)
    if a.size and a.dtype.kind not in "iu":
        raise TypeError(f"{what} must hold integer positions")
    a = a.astype(np.int64, copy=False)
    if a.size and (a.min() < 0 or a.max() >= size):
        raise IndexError(f"{what} position out of range [0, {size})")
    return a


def as_view(x) -> "GenotypeView":
    """``x`` if it is a `GenotypeView`, else ``x.genotypes`` (a cohort)."""
    if isinstance(x, GenotypeView):
        return x
    g = getattr(x, "genotypes", None)
    if isinstance(g, GenotypeView):
        return g
    raise TypeError("expected a GenotypeView or a cohort with a .genotypes GenotypeView")


class GenotypeView:
    """A lazy ``(n, m)`` genotype matrix: individuals × sites of a genome store.

    Parameters
    ----------
    store : GenomeStore
        Where the genotypes are decoded from.
    individuals : (n,) int array
        Global indices, in the row order of the view. Repeats are allowed (a view of the
        mothers of a set of siblings repeats each mother), but then the in-sample frequencies
        count a repeated individual once per row, and `grm` refuses the view.
    sites : None, slice, boolean mask or (m,) int array, optional
        Global site indices, strictly increasing (default: all sites of the map).
    freq : (m,) float64, optional
        In-sample frequencies of allele ``"A"`` if already known (they are otherwise computed by
        one streaming pass on first use). Used by `subset` when only sites change.

    Attributes
    ----------
    n, m : int
    individuals : (n,) int64, read-only
    sites : (m,) int64, read-only
    map : GenomeMap
        The store's map restricted to ``sites`` (same tick axis).
    freq : (m,) float64
        In-sample frequency of allele ``"A"``, computed once by streaming.

    Notes
    -----
    Decoding is done by the store in site blocks; nothing larger than one block is held unless
    `dosages` is called. The view is a snapshot of a set of individuals: if the store later drops
    their generation (``DenseStore.retain``) decoding raises.
    """

    def __init__(self, store: GenomeStore, individuals, sites=None, *, freq=None) -> None:
        if not isinstance(store, GenomeStore):
            raise TypeError("store must be a GenomeStore")
        ind = store._as_individuals(individuals).copy()
        if ind.shape[0] == 0:
            raise ValueError("a GenotypeView needs at least one individual")
        idx = _as_sorted_sites(sites, store.n_sites)
        if idx.shape[0] == 0:
            raise ValueError("a GenotypeView needs at least one site")
        ind.setflags(write=False)
        idx.setflags(write=False)
        self.store = store
        self.individuals = ind
        self.sites = idx
        self._map: GenomeMap | None = None
        self._reader: GenotypeReader | None = None
        self._freq = None
        if freq is not None:
            f = np.array(freq, dtype=np.float64).reshape(-1)
            if f.shape[0] != idx.shape[0]:
                raise ValueError("freq must have one entry per site")
            f.setflags(write=False)
            self._freq = f

    # -- basic properties -------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Number of individuals."""
        return int(self.individuals.shape[0])

    @property
    def m(self) -> int:
        """Number of sites."""
        return int(self.sites.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.m)

    @property
    def map(self) -> GenomeMap:
        """The store's map restricted to the view's sites."""
        if self._map is None:
            self._map = self.store.map.subset(self.sites)
        return self._map

    @property
    def chrom_bounds(self) -> np.ndarray:
        """(k+1,) int64 positions where the view's chromosomes start (and its end)."""
        chrom = self.store.map.chrom[self.sites]
        cut = np.flatnonzero(chrom[1:] != chrom[:-1]) + 1
        return np.concatenate([[0], cut, [self.m]]).astype(np.int64)

    @property
    def freq(self) -> np.ndarray:
        """(m,) float64 in-sample frequency of allele ``"A"`` (one streaming pass, cached)."""
        if self._freq is None:
            total = np.zeros(self.m, dtype=np.int64)
            w = default_block_size(self.n, 1)
            for a in range(0, self.m, w):
                b = min(self.m, a + w)
                total[a:b] = self._decode(a, b).sum(axis=0, dtype=np.int64)
            f = total / (2.0 * self.n)
            f.setflags(write=False)
            self._freq = f
        return self._freq

    def __repr__(self) -> str:
        return f"GenotypeView(n={self.n}, m={self.m})"

    # -- decoding ---------------------------------------------------------------------------

    def _decode(self, a: int, b: int) -> np.ndarray:
        """(n, b-a) uint8 dosages of view positions ``a..b-1``."""
        g = self.sites[a:b]
        if g.shape[0] and int(g[-1]) - int(g[0]) == g.shape[0] - 1:
            g = slice(int(g[0]), int(g[-1]) + 1)
        return self.reader.genotypes(g)

    @property
    def reader(self) -> GenotypeReader:
        """The store's decoder of the view's individuals (`GenomeStore.reader`), made once."""
        if self._reader is None:
            self._reader = self.store.reader(self.individuals)
        return self._reader

    def _scale(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        p = self.freq[a:b]
        sd = np.sqrt(2.0 * p * (1.0 - p))
        inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 0)
        return 2.0 * p, inv

    def _block(self, a: int, b: int, standardize: bool, dtype) -> np.ndarray:
        x = self._decode(a, b)
        if not standardize:
            return x if np.dtype(dtype) == np.uint8 else x.astype(dtype)
        mu, inv = self._scale(a, b)
        z = x.astype(dtype)
        z -= mu.astype(dtype)
        z *= inv.astype(dtype)
        return z

    def block_slices(self, block_size: int | None = None, *, by_chromosome: bool = False,
                     itemsize: int = 4) -> list[slice]:
        """The site slices `blocks` would yield (positions in the view)."""
        w = default_block_size(self.n, itemsize) if block_size is None else int(block_size)
        if w < 1:
            raise ValueError("block_size must be positive")
        bounds = self.chrom_bounds if by_chromosome else np.array([0, self.m])
        out = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            for a in range(int(lo), int(hi), w):
                out.append(slice(a, min(int(hi), a + w)))
        return out

    def blocks(self, block_size: int | None = None, *, standardize: bool = True,
               dtype=np.float32, by_chromosome: bool = False
               ) -> Iterator[tuple[slice, np.ndarray]]:
        """Iterate over the matrix in blocks of consecutive sites.

        Parameters
        ----------
        block_size : int, optional
            Sites per block (default `default_block_size` for ``dtype``).
        standardize : bool
            Yield ``(x - 2p) / sqrt(2p(1-p))`` (monomorphic columns 0) rather than dosages.
        dtype : numpy dtype
            Dtype of the yielded blocks (``np.uint8`` only with ``standardize=False``).
        by_chromosome : bool
            Never let a block span two chromosomes (blocks restart at each chromosome).

        Yields
        ------
        (slice, (n, w) ndarray)
            Positions of the block's sites in the view, and the block (a fresh array).
        """
        dtype = np.dtype(dtype)
        if standardize and dtype.kind != "f":
            raise ValueError("standardized blocks need a floating-point dtype")
        for sl in self.block_slices(block_size, by_chromosome=by_chromosome,
                                    itemsize=dtype.itemsize):
            yield sl, self._block(sl.start, sl.stop, standardize, dtype)

    def dosages(self, sites=None) -> np.ndarray:
        """(n, m') uint8 dosages of allele ``"A"``, materialized.

        ``sites`` are positions in the view (default all); any order is accepted.
        """
        pos = _positions(sites, self.m, "sites")
        if pos.size == 0:
            return np.zeros((self.n, 0), dtype=np.uint8)
        order = np.argsort(pos, kind="stable")
        sp = pos[order]
        uniq, inv = np.unique(sp, return_inverse=True)
        sub = GenotypeView(self.store, self.individuals, self.sites[uniq])
        sub._reader = self._reader
        x = sub._decode(0, sub.m)
        out = np.empty((self.n, pos.shape[0]), dtype=np.uint8)
        out[:, order] = x[:, inv.reshape(-1)]
        return out

    def standardized(self, sites=None, dtype=np.float64) -> np.ndarray:
        """(n, m') standardized matrix, materialized (for small problems and tests)."""
        pos = _positions(sites, self.m, "sites")
        x = self.dosages(pos).astype(dtype)
        p = self.freq[pos]
        sd = np.sqrt(2.0 * p * (1.0 - p))
        inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 0)
        return ((x - 2.0 * p) * inv).astype(dtype, copy=False)

    # -- products ---------------------------------------------------------------------------

    def matvec(self, v, block_size: int | None = None) -> np.ndarray:
        """``Z v`` for the standardized matrix ``Z``, streaming, in float64.

        Parameters
        ----------
        v : (m,) or (m, k) array

        Returns
        -------
        (n,) or (n, k) float64
        """
        v = np.asarray(v, dtype=np.float64)
        if v.shape[0] != self.m or v.ndim not in (1, 2):
            raise ValueError(f"v must have shape ({self.m},) or ({self.m}, k)")
        out = np.zeros((self.n,) + v.shape[1:], dtype=np.float64)
        for sl, z in self.blocks(block_size, dtype=np.float64):
            out += z @ v[sl]
        return out

    def rmatvec(self, u, block_size: int | None = None) -> np.ndarray:
        """``Zᵀ u`` for the standardized matrix ``Z``, streaming, in float64.

        Parameters
        ----------
        u : (n,) or (n, k) array

        Returns
        -------
        (m,) or (m, k) float64
        """
        u = np.asarray(u, dtype=np.float64)
        if u.shape[0] != self.n or u.ndim not in (1, 2):
            raise ValueError(f"u must have shape ({self.n},) or ({self.n}, k)")
        out = np.empty((self.m,) + u.shape[1:], dtype=np.float64)
        for sl, z in self.blocks(block_size, dtype=np.float64):
            out[sl] = z.T @ u
        return out

    # -- derived views and exports ----------------------------------------------------------

    def subset(self, individuals=None, sites=None) -> "GenotypeView":
        """A view on some of the rows and/or columns (positions in this view).

        Rows keep the order given; sites are sorted. Frequencies are recomputed in the new
        sample, except when only sites are subset (then they are carried over).
        """
        ipos = None if individuals is None else _positions(individuals, self.n, "individuals")
        spos = np.unique(_positions(sites, self.m, "sites"))
        ind = self.individuals if ipos is None else self.individuals[ipos]
        freq = self._freq[spos] if (ipos is None and self._freq is not None) else None
        out = GenotypeView(self.store, ind, self.sites[spos], freq=freq)
        if ipos is None:
            out._reader = self._reader
        return out

    def packed_bed(self, block_size: int | None = None) -> np.ndarray:
        """PLINK .bed genotype matrix, SNP-major: ``(m, ceil(n/4))`` uint8, without the header.

        Allele ``"A"`` (the counted allele) is A1: dosage 2 -> ``00``, 1 -> ``10``, 0 -> ``11``;
        individual ``i`` of a site occupies bits ``2*(i % 4)`` and ``2*(i % 4)+1`` of byte
        ``i // 4``; padding individuals in the last byte are ``00``. There are no missing calls.
        Prepend ``b"\\x6c\\x1b\\x01"`` to write a .bed file. Built by streaming over site blocks
        aligned to founder tile width (``decode_width`` when larger than 256, capped at 4096) and
        fusing mosaic decoding directly into 2-bit PLINK .bed bytes.
        """
        n, m = self.n, self.m
        nb = (n + 3) // 4
        out = np.empty((m, nb), dtype=np.uint8)
        if block_size is None:
            dw = int(getattr(self.store.founders, "decode_width", 0) or 0)
            w = min(max(256, dw), 4096)
        else:
            w = int(block_size)
        reader = self.reader
        for a in range(0, m, w):
            b = min(m, a + w)
            g = self.sites[a:b]
            if g.shape[0] and int(g[-1]) - int(g[0]) == g.shape[0] - 1:
                g = slice(int(g[0]), int(g[-1]) + 1)
            reader.packed_bed_into(g, out, a)
        return out


def _pack_bed_block(dosage: np.ndarray, missing: int | None = None) -> np.ndarray:
    """Pack one (people, sites) block of A1 dosages in SNP-major BED order."""
    n, w = dosage.shape
    nb = (n + 3) // 4
    code = np.zeros((4 * nb, w), dtype=np.uint8)  # padding codes stay 00
    calls = code[:n]
    calls[:] = dosage
    calls ^= 3                                  # 0, 1, 2 -> 3, 2, 1
    calls -= dosage == 2                        # A1/A1 uses 00
    if missing is not None:
        calls[dosage == missing] = 1
    c = code.reshape(nb, 4, w)
    packed = c[:, 0] | (c[:, 1] << 2)
    packed |= c[:, 2] << 4
    packed |= c[:, 3] << 6
    return packed.T


def unpack_bed(packed: np.ndarray, n: int) -> np.ndarray:
    """Inverse of `GenotypeView.packed_bed`: (n, m) uint8 dosages of A1 (missing ``01`` -> 255)."""
    packed = np.asarray(packed, dtype=np.uint8)
    m = packed.shape[0]
    codes = np.empty((m, packed.shape[1] * 4), dtype=np.uint8)
    for k in range(4):
        codes[:, k::4] = (packed >> (2 * k)) & 3
    lut = np.array([2, 255, 1, 0], dtype=np.uint8)
    return np.ascontiguousarray(lut[codes[:, :n]].T)
