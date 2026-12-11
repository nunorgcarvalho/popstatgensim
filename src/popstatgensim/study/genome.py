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


class Sites(GenomeSpec, kind="sites"):
    """The genome slot of founders that supply their own map (`founders.Coalescent`,
    `founders.TreeSequence`; design note ``deep_time_design.md`` 5.1): which of their sites to
    keep (`founders.sites`).

    ``select``: ``"sequence"`` (every site polymorphic among the founders), ``"maf>=x"``,
    ``"array"`` (the versioned array-like ascertainment rule; ``"array/<v>"`` pins a version)
    or ``"positions"`` (the sites at ``chrom`` (chromosome index, in the founder spec's
    order) and ``pos_bp``; positions where no site segregates are dropped and counted in the
    selection report). The default ``"array"`` is provisional (the user's call). ``sex_ratio_fm``
    and ``interference_nu`` are set on the map built from the founders.
    """

    select: str = "array"
    chrom: NDArray[np.int64] | None = None
    pos_bp: NDArray[np.int64] | None = None
    sex_ratio_fm: float | None = None
    interference_nu: float | None = None

    def validate(self):
        from ..founders.sites import parse_rule

        rule = parse_rule(self.select)
        given = self.chrom is not None or self.pos_bp is not None
        if rule.kind == "positions":
            if self.chrom is None or self.pos_bp is None or self.chrom.shape != self.pos_bp.shape \
                    or self.chrom.ndim != 1:
                raise ValueError("select 'positions' needs chrom and pos_bp arrays of one length")
        elif given:
            raise ValueError("chrom and pos_bp are for select 'positions'")

    def build(self) -> GenomeMap:
        from ..core.errors import SpecError

        raise SpecError("a 'sites' genome is a site selection: its map is made by founders that "
                        "supply one (founders.Coalescent, founders.TreeSequence)")

    def positions_on(self, c: int) -> np.ndarray:
        """Base-pair positions wanted on chromosome index ``c`` (sorted)."""
        return np.sort(np.asarray(self.pos_bp)[np.asarray(self.chrom) == c])

    def decorate(self, mp: GenomeMap) -> GenomeMap:
        """The map with this slot's sex ratio and interference."""
        return self._sexed(mp)
