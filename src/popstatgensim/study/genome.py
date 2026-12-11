"""`GenomeSpec`: the spec form of a `GenomeMap`.

The kinds are the recipes `GenomeMap.to_dict` already writes (``uniform``, ``human_like``,
``unlinked_sites``) and ``arrays`` for any other map. Written as a spec, every recipe argument is
a field with its default, so a completed study spells them all out. The exception is the
optional sex-specific maps (``sex_ratio_fm``, and the ``*_female``/``*_male`` arrays of
``arrays``) and the crossover interference (``interference_nu``, `GenomeMap.with_interference`):
they are written only when set, so a study without them keeps its digest (and its seeds).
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

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        for k in _OPTIONAL:
            if k in out and out[k] is None:
                del out[k]      # optional: a map without sex-specific maps keeps its digest
        return out

    def _sexed(self, mp: GenomeMap) -> GenomeMap:
        ratio = getattr(self, "sex_ratio_fm", None)
        mp = mp if ratio is None else mp.with_sex_ratio(ratio)
        return mp.with_interference(getattr(self, "interference_nu", None))


_OPTIONAL = ("sex_ratio_fm", "pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male",
             "interference_nu")


class Uniform(GenomeSpec, kind="uniform"):
    """`GenomeMap.uniform`: evenly spaced sites on equal chromosomes (``sex_ratio_fm``: see
    `GenomeMap.with_sex_ratio`; ``interference_nu``: `GenomeMap.with_interference`)."""

    n_sites: int
    n_chrom: int = 1
    morgans: float = 1.0
    bp_per_cm: float = 1e6
    sex_ratio_fm: float | None = None
    interference_nu: float | None = None

    def build(self) -> GenomeMap:
        return self._sexed(GenomeMap.uniform(self.n_sites, self.n_chrom, self.morgans,
                                             self.bp_per_cm))


class HumanLike(GenomeSpec, kind="human_like"):
    """`GenomeMap.human_like`: human-like autosomes."""

    n_sites: int
    n_chrom: int = 22
    sex_ratio_fm: float | None = None
    interference_nu: float | None = None

    def build(self) -> GenomeMap:
        return self._sexed(GenomeMap.human_like(self.n_sites, self.n_chrom))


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
    sex_ratio_fm: float | None = None
    pos_cm_female: NDArray[np.float64] | None = None
    pos_cm_male: NDArray[np.float64] | None = None
    chrom_cm_female: NDArray[np.float64] | None = None
    chrom_cm_male: NDArray[np.float64] | None = None
    interference_nu: float | None = None

    def build(self) -> GenomeMap:
        return GenomeMap(self.chrom, self.pos_bp, self.pos_cm, self.chrom_cm,
                         unlinked=self.unlinked, sex_ratio_fm=self.sex_ratio_fm,
                         pos_cm_female=self.pos_cm_female, pos_cm_male=self.pos_cm_male,
                         chrom_cm_female=self.chrom_cm_female, chrom_cm_male=self.chrom_cm_male,
                         interference_nu=self.interference_nu)
