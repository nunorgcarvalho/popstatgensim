"""Founders from outside the package: given arrays, and (later) a coalescent simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..core.errors import require
from ..genome.founders import PACK_THRESHOLD, FounderHaplotypes
from ..genome.map import GenomeMap
from .base import Founders, FounderSpec

__all__ = ["FromArrays", "Coalescent"]


class FromArrays(FounderSpec, kind="from_arrays"):
    """Founders given explicitly.

    Parameters
    ----------
    haplotypes : (2*n, M) array of 0/1
        Rows ``2*i`` and ``2*i+1`` are the haplotypes of founder ``i``. Stored as int8 (the
        canonical dtype, so the spec round-trips through JSON).
    deme : (n,) int array or None
        Deme of each founder (default all 0).
    deme_names : tuple of str or None
        Default ``"deme<k>"``.

    `generate` draws nothing; ``map`` must have ``M`` sites. The spec holds the full array, so
    its `to_dict` is as large as the data (fine for tests and small panels).
    """

    haplotypes: NDArray[np.int8]
    deme: NDArray[np.int64] | None = None
    deme_names: tuple[str, ...] | None = None

    def validate(self):
        h = self.haplotypes
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[0] % 2 or h.shape[1] < 1:
            raise ValueError("haplotypes must be a (2*n, M) array with n >= 1 and M >= 1")
        if h.min() < 0 or h.max() > 1:
            raise ValueError("haplotypes must hold 0/1 integers")
        n = h.shape[0] // 2
        if self.deme is not None:
            d = self.deme
            if d.shape != (n,) or d.min() < 0:
                raise ValueError(f"deme must be an (n,) = ({n},) array of non-negative integers")
        n_demes = 1 if self.deme is None else int(self.deme.max()) + 1
        if self.deme_names is not None and len(self.deme_names) < n_demes:
            raise ValueError(f"deme_names needs at least {n_demes} names")

    def generate(self, map: GenomeMap, rng: np.random.Generator | None = None, *,
                 packed: bool | None = None) -> Founders:
        h = self.haplotypes
        if map.n_sites != h.shape[1]:
            raise ValueError(f"haplotypes have {h.shape[1]} sites but the map has {map.n_sites}")
        n = h.shape[0] // 2
        deme = np.zeros(n, np.int32) if self.deme is None else self.deme.astype(np.int32)
        names = (list(self.deme_names) if self.deme_names is not None
                 else [f"deme{k}" for k in range(int(deme.max()) + 1)])
        if packed is None:
            packed = h.size > PACK_THRESHOLD
        haps = FounderHaplotypes(h, packed=packed)
        return Founders(haps, deme, names, haps.allele_freq())


class Coalescent(FounderSpec, kind="coalescent"):
    """Founders from a coalescent simulation with msprime (optional dependency).

    Declared so that manifests can name it; not implemented yet. `generate` raises
    `OptionalDependencyError` when msprime is missing (``pip install
    'popstatgensim[coalescent]'``), and NotImplementedError otherwise.
    """

    n: int
    ne: float = 10_000.0

    def validate(self):
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")
        if not self.ne > 0:
            raise ValueError(f"ne must be > 0, got {self.ne}")

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        require("msprime", "coalescent")
        raise NotImplementedError("founders.Coalescent is declared but not implemented yet; use "
                                  "founders.Copying for founders with linkage disequilibrium")
