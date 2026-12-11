"""Founder haplotypes: the only place alleles are stored (design section 4.3)."""

from __future__ import annotations

import numpy as np

__all__ = ["FounderHaplotypes"]

#: Store bit-packed by default when ``K * M`` exceeds this.
PACK_THRESHOLD = 2**28
#: Bound on temporary unpacked memory in `allele_freq` of a packed store.
_CHUNK_BYTES = 2**26


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _as_index(idx, n: int, name: str) -> np.ndarray:
    idx = np.asarray(idx)
    if idx.ndim != 1:
        raise ValueError(f"{name} must be a 1-D integer array")
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    if idx.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integers")
    idx = idx.astype(np.int64, copy=False)
    if idx.min() < 0 or idx.max() >= n:
        raise IndexError(f"{name} out of range [0, {n})")
    return idx


class FounderHaplotypes:
    """Alleles (0/1) of ``K = 2*N0`` founder haplotypes at ``M`` sites.

    Row ``2*i + k`` is haplotype ``k`` of founder ``i``.

    Parameters
    ----------
    alleles : (K, M) array of 0/1
        Copied on construction (any integer or bool dtype).
    packed : bool or None
        Store one bit per allele. ``None`` packs when ``K * M > 2**28``.

    Notes
    -----
    `block` and `take` always return unpacked uint8. Both accept an optional ``rows`` argument
    (founder haplotype ids, an extension of the contract) so callers can read only the
    haplotypes they need.
    """

    def __init__(self, alleles: np.ndarray, packed: bool | None = None) -> None:
        a = np.asarray(alleles)
        if a.ndim != 2:
            raise ValueError("alleles must be a 2-D (K, M) array")
        if a.dtype != np.bool_ and a.dtype.kind not in "iu":
            raise TypeError("alleles must hold integers 0/1")
        if a.size and (a.min() < 0 or a.max() > 1):
            raise ValueError("alleles must be 0 or 1")
        k, m = a.shape
        if k == 0 or m == 0:
            raise ValueError("need at least one haplotype and one site")
        if packed is None:
            packed = k * m > PACK_THRESHOLD
        self._n_haps = int(k)
        self._n_sites = int(m)
        if packed:
            self._bits = _readonly(np.packbits(a.astype(np.uint8, copy=False), axis=1))
            self._alleles = None
        else:
            self._bits = None
            self._alleles = _readonly(np.array(a, dtype=np.uint8, order="C", copy=True))

    @classmethod
    def from_packed(cls, bits: np.ndarray, n_sites: int, copy: bool = True) -> "FounderHaplotypes":
        """Wrap ``np.packbits(alleles, axis=1)`` output (stored packed).

        With ``copy=False`` the store takes ownership of ``bits`` instead of copying it (for
        large founder sets, where a copy would double the peak memory): ``bits`` must then be a
        writeable, C-contiguous uint8 ``numpy.ndarray``; its padding bits are cleared in place
        and it is made read-only. Anything else raises ValueError rather than copying silently.
        """
        if not copy and not isinstance(bits, np.ndarray):
            raise ValueError("copy=False needs bits to be a numpy array")
        bits = np.asarray(bits)
        n_sites = int(n_sites)
        if bits.ndim != 2 or bits.dtype != np.uint8:
            raise ValueError("bits must be a 2-D uint8 array")
        if n_sites < 1 or bits.shape[1] != (n_sites + 7) // 8 or bits.shape[0] == 0:
            raise ValueError("bits must have shape (K, ceil(n_sites / 8)) with K >= 1")
        if copy:
            bits = np.array(bits, order="C", copy=True)
        elif not (bits.flags.c_contiguous and bits.flags.writeable):
            raise ValueError("copy=False needs a writeable, C-contiguous bits array")
        if n_sites % 8:
            bits[:, -1] &= np.uint8((0xFF << (8 - n_sites % 8)) & 0xFF)
        self = cls.__new__(cls)
        self._n_haps = int(bits.shape[0])
        self._n_sites = n_sites
        self._bits = _readonly(bits)
        self._alleles = None
        return self

    # -- shape ------------------------------------------------------------------------------

    @property
    def n_haplotypes(self) -> int:
        """Number of founder haplotypes ``K``."""
        return self._n_haps

    @property
    def n_sites(self) -> int:
        """Number of sites ``M``."""
        return self._n_sites

    @property
    def packed(self) -> bool:
        """Whether alleles are stored one bit each."""
        return self._bits is not None

    @property
    def nbytes(self) -> int:
        """Bytes held by the allele storage."""
        return int((self._bits if self.packed else self._alleles).nbytes)

    # -- reads ------------------------------------------------------------------------------

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        """Alleles at sites ``start:stop`` as (K, stop-start) uint8 (rows ``rows`` if given).

        For unpacked storage and ``rows=None`` this is a read-only view.
        """
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        if not self.packed:
            if rows is None:
                return self._alleles[:, start:stop]
            return self._alleles[rows, start:stop]
        b0, b1 = start >> 3, (stop + 7) >> 3
        src = self._bits[:, b0:b1] if rows is None else self._bits[rows, b0:b1]
        out = np.unpackbits(src, axis=1, count=stop - 8 * b0)
        if start > 8 * b0:
            out = np.ascontiguousarray(out[:, start - 8 * b0:])
        return out

    def take(self, sites, rows=None) -> np.ndarray:
        """Alleles at the given sites as (K, len(sites)) uint8 (rows ``rows`` if given)."""
        sites = _as_index(sites, self._n_sites, "sites")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        if not self.packed:
            if rows is None:
                return np.take(self._alleles, sites, axis=1)
            return self._alleles[np.ix_(rows, sites)]
        byte_idx = sites >> 3
        if rows is None:
            out = np.take(self._bits, byte_idx, axis=1)
        else:
            out = self._bits[np.ix_(rows, byte_idx)]
        shift = (7 - (sites & 7)).astype(np.uint8)
        np.right_shift(out, shift, out=out)
        np.bitwise_and(out, np.uint8(1), out=out)
        return out

    def polymorphic(self, sites) -> np.ndarray:
        """Bool mask: the ``K`` founder haplotypes carry both alleles at each of ``sites``
        (``0 < allele_freq(sites) < 1``)."""
        f = np.asarray(self.allele_freq(sites), dtype=np.float64)
        return (f > 0) & (f < 1)

    def allele_freq(self, sites=None) -> np.ndarray:
        """Float64 frequency of allele 1 over the ``K`` founder haplotypes: at every site
        (``(M,)``, the default) or at ``sites`` (an int array)."""
        if sites is not None:
            sites = _as_index(sites, self._n_sites, "sites")
            out = np.empty(sites.shape[0], dtype=np.float64)
            step = max(1, _CHUNK_BYTES // max(self._n_haps, 1))
            for s0 in range(0, sites.shape[0], step):
                blk = self.take(sites[s0:s0 + step])
                out[s0:s0 + step] = blk.sum(axis=0, dtype=np.int64) / self._n_haps
            return out
        if not self.packed:
            return self._alleles.sum(axis=0, dtype=np.int64) / self._n_haps
        total = np.zeros(self._n_sites, dtype=np.int64)
        step = max(1, _CHUNK_BYTES // max(self._n_sites, 1))
        for r0 in range(0, self._n_haps, step):
            chunk = np.unpackbits(self._bits[r0:r0 + step], axis=1, count=self._n_sites)
            total += chunk.sum(axis=0, dtype=np.int64)
        return total / self._n_haps

    def __repr__(self) -> str:
        how = "packed" if self.packed else "uint8"
        return f"FounderHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, {how})"
