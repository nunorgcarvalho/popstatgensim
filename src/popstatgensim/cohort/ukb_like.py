"""A UK Biobank-like cohort: population, birth years and recruitment fitted to UKB's family structure.

`ukb_like_cohort` simulates a population and recruits a cohort whose related pairs, full-sibling
groups and families occur at UK Biobank's rates per participant (`family_structure.
UKB_FAMILY_COUNTS`, from KING up to third degree), at any cohort size: the rates depend on the
fraction of the eligible population recruited, not on its size, so a 10,000-person cohort has
UK Biobank's relative structure, and its counts scaled by 487,661 / n are UK Biobank's.
The pieces (see ``docs/architecture/ukb_like_cohort.md`` for the fit and its residuals):

* **Mating**: the ``"uk_1970"`` partner-number and offspring-number presets (UK multi-partner
  fertility and completed family size) with partners matched by age (`Assortment` on the
  source ``"age"``, r = 0.9).
* **Birth years**, drawn during the run (`BirthYearModel.realistic_couples`: the forward model
  with a couple term, so spouses are 4-5 years apart in SD while the parent-child gap keeps its
  SD of about 6 years). Birth years spread each generation over about 9 years (SD), so the
  recruitment window holds parts of three generations, as a real population's does, and
  parents and children can both be recruited.
* **Recruitment** (`SamplingDesign` preset ``"ukb_like_families"``): births 1937-1970 (UK
  Biobank's ages 40-69 at recruitment in 2006-2010), 2.6% recruited at random, plus
  family-based enrichment fitted to the counts: each full sibling, parent and child of a
  recruit is added with probability 0.015, and each partner of a member with probability 0.32
  (spouses taking part together, which is what makes both parents of a participant genotyped).

The population is sized from the cohort wanted (`UKB_LIKE["yield"]` participants per
individual of a generation); it runs `UKB_LIKE["generations"]` generations so that every
member has at least six generations of pedigree above it (relationships and exact IBD to
third cousins).
"""

from __future__ import annotations

import math

from .sampling import SampledCohort, SamplingDesign, sample_cohort

__all__ = ["UKB_LIKE", "ukb_like_mating", "ukb_like_birth_years", "ukb_like_population",
           "ukb_like_cohort"]

#: The fitted recipe (the sampling design is ``DESIGNS["ukb_like_families"]``).
UKB_LIKE: dict = {
    "partners": "uk_1970",
    "offspring": "uk_1970",
    "age_assortment": 0.9,
    "birth_years": {"method": "forward", "couple_sd": 4.3},
    "generations": 10,
    "design": "ukb_like_families",
    # cohort members per individual of one generation (measured with the fitted design)
    "yield": 0.040,
}


def ukb_like_mating(assortment=None):
    """The recipe's `Mating`. ``assortment`` replaces the age matching (keep ``"age"`` in its
    index, e.g. ``Assortment(r=0.9, on={"age": 1.0, "edu": 0.5})``, or the birth-year spread
    and couple ages change)."""
    from ..mating import Assortment, Mating, Offspring, Partners

    if assortment is None:
        assortment = Assortment(r=UKB_LIKE["age_assortment"], on="age")
    return Mating(partners=Partners.preset(UKB_LIKE["partners"]),
                  offspring=Offspring.preset(UKB_LIKE["offspring"]), assortment=assortment)


def ukb_like_birth_years():
    """The recipe's `BirthYearModel` (drawn during the run)."""
    from ..population import BirthYearModel

    return BirthYearModel(**UKB_LIKE["birth_years"])


def ukb_like_population(n_cohort: int = 10_000, *, genome=None, seed: int | None = None,
                        traits=None, generations: int | None = None, mating=None,
                        run: bool = True, **kwargs):
    """A `Population` sized and set up for a UK Biobank-like cohort of about ``n_cohort``.

    Parameters
    ----------
    n_cohort : int
        Cohort size wanted; each generation has ``ceil(n_cohort / UKB_LIKE["yield"])``
        individuals (the cohort's size varies by about 1% between seeds).
    genome : GenomeMap, optional
        Default ``GenomeMap.human_like(10_000)`` (22 autosomes, 35.6 Morgans: realistic spread
        of realized kinship, which moves pairs across KING's degree bounds).
    seed, traits : optional
        Passed to `Population`.
    generations : int, optional
        Default `UKB_LIKE["generations"]`.
    mating : Mating, optional
        Default `ukb_like_mating()`.
    run : bool
        Run the generations (default); False returns the founders only.
    **kwargs
        Passed to `Population` (``storage``, ``keep_genotypes``, ...).
    """
    import popstatgensim as psg

    n = int(math.ceil(n_cohort / UKB_LIKE["yield"]))
    n += n % 2
    genome = psg.GenomeMap.human_like(10_000) if genome is None else genome
    pop = psg.Population(genome=genome, founders=psg.founders.Independent(n=n), traits=traits,
                         mating=ukb_like_mating() if mating is None else mating, seed=seed,
                         birth_years=ukb_like_birth_years(), **kwargs)
    if run:
        pop.run(UKB_LIKE["generations"] if generations is None else generations)
    return pop


def ukb_like_cohort(n_cohort: int = 10_000, *, pop=None, seed: int | None = None,
                    sampling_seed: int | None = None, **kwargs) -> SampledCohort:
    """Simulate a population (`ukb_like_population`, unless ``pop`` is given) and recruit a UK
    Biobank-like cohort from it with the ``"ukb_like_families"`` design.

    ``kwargs`` go to `ukb_like_population`. Tabulate the result with
    ``family_structure(result.cohort)`` and compare with ``.compare()``.
    """
    if pop is None:
        pop = ukb_like_population(n_cohort, seed=seed, **kwargs)
    elif kwargs:
        raise TypeError("population arguments given together with pop=")
    return sample_cohort(pop, SamplingDesign.preset(UKB_LIKE["design"]), seed=sampling_seed)

