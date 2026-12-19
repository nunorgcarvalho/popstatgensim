"""Generic population families: random mating, demes and assortative mating (design section 6).

Three small recipes for populations of discrete generations, each a family of
`PopulationFamily`. They carry no fit; their versions fix only what the name says (the number of
generations) and leave the rest free, given at use::

    profiles.population("random_mating")                       # five generations
    profiles.population("demes", fst=0.05, migration=0.2)      # two demes, 20% migration
    profiles.population("assortative", r=0.6, generations=8)   # primary assortment on trait y

``n_per_generation`` is the size of every generation. For ``demes`` it is split evenly, so a size
that ``k`` does not divide loses the remainder.

``founders`` (free, default ``"independent"``) can be ``"realistic"``: linkage disequilibrium and
the UK Biobank array's allele frequency spectrum (`founders.realistic`, D-0134)::

    profiles.population("random_mating", founders="realistic")

Slots: ``genome`` (default: 2000 sites on two chromosomes of one Morgan each, a genome spec dict
or a `GenomeMap`) and ``traits`` (an `Architecture` or its dict; default none, except for
``assortative``, whose default is one trait ``y``, half heritable). Birth years are always drawn
during the run (``method: forward``), so calendar windows can be used on these populations;
they follow the default `BirthYearModel` (the latest generation is born about 1985), and what the
population provides is therefore ``birth_years: true`` (range not stated).
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

from ...core.spec import Spec
from ..base import PopulationFamily
from ..refs import ProfileError
from ._founders import check_genome_slot, founder_refs, founder_spec

__all__ = ["RandomMating", "Demes", "Assortative", "DEFAULT_GENOME", "DEFAULT_TRAIT"]

#: Default ``genome`` slot: 2000 sites on two chromosomes of one Morgan each.
DEFAULT_GENOME = {"kind": "uniform", "n_sites": 2000, "n_chrom": 2, "morgans": 2.0}
#: Default ``traits`` slot of ``assortative``: one trait ``y``, additive variance 0.5, noise 0.5.
DEFAULT_TRAIT = {"traits": [{"name": "y", "components": [
    {"kind": "additive", "var": 0.5, "n_causal": 100}, {"kind": "noise", "var": 0.5}]}],
    "correlations": []}


def _plain(obj) -> Any:
    """A Spec (or anything with ``to_dict``) as its dict; other values unchanged."""
    return obj.to_dict() if hasattr(obj, "to_dict") and not isinstance(obj, Mapping) else obj


def _genome(slot) -> dict:
    from ...genome.map import GenomeMap
    from ...study.genome import GenomeSpec

    slot = DEFAULT_GENOME if slot is None else slot
    return GenomeSpec.of(slot).to_dict() if isinstance(slot, GenomeMap) else _plain(slot)


def _trait_names(traits: dict) -> list[str]:
    return [t["name"] for t in traits.get("traits", ())]


class _Generic(PopulationFamily, abstract=True):
    """What the generic families share: the number of generations, the offspring law and the
    storage options.

    ``offspring_pmf``: probabilities of 0, 1, 2, ... children per couple (retargeted to the mean
    that keeps the size constant); null is Poisson. ``keep_genotypes`` (``"all"`` or a number of
    generations) and ``track_origin`` (the founder origin of every segment, for true IBD) are
    passed to the population's storage; they matter on a map of unlinked sites.

    ``founders``: ``"independent"`` (default: sites in linkage equilibrium, frequencies uniform
    on 0.05-0.95, so theory checks stay exact) or ``"realistic"`` (`founders.realistic`:
    linkage disequilibrium by copying a small panel, frequencies from the UK Biobank array's
    spectrum; needs a linked genome; D-0134) or ``"coalescent"`` (`founders.Coalescent`, with
    the ``coalescent`` parameter; the genome slot is then a site selection, ``{kind: sites}``;
    ``random_mating`` and ``assortative`` only).
    """

    generations: int = 5
    offspring_pmf: tuple[float, ...] | None = None
    keep_genotypes: int | Literal["all"] | None = None
    track_origin: bool = False
    founders: Literal["independent", "realistic", "coalescent"] = "independent"
    coalescent: dict[str, Any] | None = None

    @classmethod
    def dataset_refs(cls, values):
        return {**super().dataset_refs(values), **founder_refs(values)}

    def validate(self):
        if self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")
        if self.offspring_pmf is not None:
            if len(self.offspring_pmf) < 2 or min(self.offspring_pmf) < 0 \
                    or abs(sum(self.offspring_pmf) - 1.0) > 1e-9:
                raise ValueError("offspring_pmf must be probabilities of 0, 1, ... children "
                                 "that sum to 1")

    def _mating(self, **extra) -> dict:
        from ...mating import Mating, Offspring

        off = Offspring.poisson() if self.offspring_pmf is None \
            else Offspring.pmf(list(self.offspring_pmf))
        return Mating(offspring=off, **extra).to_dict()

    def _spec(self, n: int, slots, founders: dict, mating: dict, structure=None) -> dict:
        traits = slots.get("traits")
        genome = _genome(slots.get("genome"))
        check_genome_slot(self.founders, genome)
        spec = {
            "genome": genome,
            "founders": founders,
            "traits": _plain(traits) if traits is not None else {"traits": [],
                                                                 "correlations": []},
            "mating": mating,
            "birth_years": {"method": "forward"},
            "schedule": [{"generations": self.generations}],
        }
        if structure is not None:
            spec["structure"] = structure
        if self.keep_genotypes is not None:
            spec["keep_genotypes"] = self.keep_genotypes
        if self.track_origin:
            spec["storage_options"] = {"track_origin": True}
        return spec


class RandomMating(_Generic, kind="random_mating"):
    """One panmictic population, random mating, independent founders (falconer's ``rm`` and
    ``rm_unl``; the latter with a ``genome`` of unlinked sites, ``keep_genotypes: all`` and
    ``track_origin``; ``dense`` with ``offspring_pmf`` set)."""

    def build(self, n_per_generation, slots, data):
        return self._spec(n_per_generation, slots,
                          founder_spec(self.founders, int(n_per_generation), self.coalescent),
                          self._mating())


class Demes(_Generic, kind="demes"):
    """``k`` demes (islands) with Balding-Nichols founders at ``fst`` and a migration rate
    ``migration`` (the island model: ``Structure.islands``), mating within the demes (falconer's
    ``bn005``, ``bn05`` at ``migration=0`` and ``mig05`` at 0.2)."""

    k: int = 2
    fst: float = 0.05
    migration: float = 0.0

    def validate(self):
        super().validate()
        if self.k < 2:
            raise ValueError(f"k must be >= 2 demes, got {self.k}")
        if not 0.0 <= self.fst < 1.0:
            raise ValueError(f"fst must be in [0, 1), got {self.fst}")
        if not 0.0 <= self.migration <= 1.0:
            raise ValueError(f"migration must be in [0, 1], got {self.migration}")

    def build(self, n_per_generation, slots, data):
        from ...founders import Structured
        from ...population.structure import Structure

        per = n_per_generation // self.k
        if per < 1:
            raise ProfileError(f"{n_per_generation} individuals per generation cannot fill "
                             f"{self.k} demes")
        return self._spec(
            per * self.k, slots,
            founder_spec(self.founders, Structured.islands(self.k, n=per, fst=self.fst)),
            self._mating(), Structure.islands(self.k, n=per, m=self.migration).to_dict())


class Assortative(_Generic, kind="assortative"):
    """Primary assortative mating on trait ``trait`` with spousal correlation ``r`` in every
    generation (falconer's ``am3`` and ``am6`` at ``r`` 0.3 and 0.6 over 8 generations). The
    ``traits`` slot must contain the trait."""

    generations: int = 8
    trait: str = "y"
    r: float = 0.3
    #: The `mating.Mating` revision (name provisional): 2 standardizes the trait index within
    #: each sex; 1 (the default, what the released version 1 simulates; a family's unwritten
    #: defaults are frozen with its behavior) over both sexes pooled (audit batch 5 #19).
    mating_revision: int = 1

    def validate(self):
        super().validate()
        if not -1.0 < self.r < 1.0:
            raise ValueError(f"r must be in (-1, 1), got {self.r}")
        if isinstance(self.mating_revision, bool) or self.mating_revision not in (1, 2):
            raise ValueError(f"mating_revision must be 1 or 2, got {self.mating_revision!r}")

    def build(self, n_per_generation, slots, data):
        from ...mating import Assortment

        traits = slots.get("traits")
        traits = DEFAULT_TRAIT if traits is None else _plain(traits)
        if self.trait not in _trait_names(traits):
            raise ProfileError(f"assortment is on trait {self.trait!r}, which the traits slot does "
                             f"not have (it has {_trait_names(traits)})")
        slots = {**slots, "traits": traits}
        return self._spec(
            n_per_generation, slots,
            founder_spec(self.founders, int(n_per_generation), self.coalescent),
            self._mating(assortment=Assortment(on=self.trait, r=self.r),
                         revision=int(self.mating_revision)))
