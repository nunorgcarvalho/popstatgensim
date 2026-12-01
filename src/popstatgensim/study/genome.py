"""`GenomeSpec`: the spec form of a `GenomeMap`.

The kinds are the recipes `GenomeMap.to_dict` already writes (``uniform``, ``human_like``,
``unlinked_sites``) and ``arrays`` for any other map. Written as a spec, every recipe argument is
a field with its default, so a completed study spells them all out.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..core.spec import Spec
from ..genome.map import GenomeMap

__all__ = ["GenomeSpec"]


class GenomeSpec(Spec, abstract=True):
    """A genetic map to be built with `build`; use one of the kinds."""

    @property
    def unlinked(self) -> bool:
        """Whether the map is `GenomeMap.unlinked_sites`-like (decides the storage default)."""
        return False

    def build(self) -> GenomeMap:
        raise NotImplementedError

    @classmethod
    def of(cls, genome: GenomeMap) -> "GenomeSpec":
        """The spec of an existing map (its recipe if it was made by a constructor, else arrays)."""
        return cls.from_dict(genome.to_dict())


class Uniform(GenomeSpec, kind="uniform"):
    """`GenomeMap.uniform`: evenly spaced sites on equal chromosomes."""

    n_sites: int
    n_chrom: int = 1
    morgans: float = 1.0
    bp_per_cm: float = 1e6

    def build(self) -> GenomeMap:
        return GenomeMap.uniform(self.n_sites, self.n_chrom, self.morgans, self.bp_per_cm)


class HumanLike(GenomeSpec, kind="human_like"):
    """`GenomeMap.human_like`: human-like autosomes."""

    n_sites: int
    n_chrom: int = 22

    def build(self) -> GenomeMap:
        return GenomeMap.human_like(self.n_sites, self.n_chrom)


class UnlinkedSites(GenomeSpec, kind="unlinked_sites"):
    """`GenomeMap.unlinked_sites`: sites that all assort independently."""

    n_sites: int

    @property
    def unlinked(self) -> bool:
        return True

    def build(self) -> GenomeMap:
        return GenomeMap.unlinked_sites(self.n_sites)


class Arrays(GenomeSpec, kind="arrays"):
    """A map given by its arrays (`GenomeMap(chrom, pos_bp, pos_cm, chrom_cm)`)."""

    chrom: NDArray[np.int64]
    pos_bp: NDArray[np.int64]
    pos_cm: NDArray[np.float64]
    chrom_cm: NDArray[np.float64]
    unlinked: bool = False

    def build(self) -> GenomeMap:
        return GenomeMap(self.chrom, self.pos_bp, self.pos_cm, self.chrom_cm,
                         unlinked=self.unlinked)
