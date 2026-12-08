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

**Versions.** ``version=2`` (the default, `UKB_LIKE_V2`) replaces the 1970-cohort mating of the
recipe above with the ``"ukb_parents"`` era recipe (the parents of participants, born about 1900-1945: ONS completed
family size of the mothers' cohorts and multi-partner fertility at 0.25 times the 1970
cohort's, fitted to UK Biobank's second-degree pairs), and
recruits with age-specific participation (UK Biobank's birth-year deciles) under the
``"ukb_like_families_v2"`` design. ``version=1`` (`UKB_LIKE`, the recipe described above) stays
available and unchanged. A version 3, on the ascertainment framework, is planned. See
``docs/architecture/ukb_like_cohort.md``.
"""

from __future__ import annotations

import math

from .sampling import SampledCohort, SamplingDesign, sample_cohort

__all__ = ["UKB_LIKE", "UKB_LIKE_V2", "UKB_LIKE_VERSIONS", "DEFAULT_VERSION",
           "ukb_like_recipe", "ukb_like_mating", "ukb_like_birth_years", "ukb_like_population",
           "ukb_like_cohort"]

#: Version 1, the first fitted recipe (the sampling design is ``DESIGNS["ukb_like_families"]``).
#: Available as ``version=1``; no longer the default.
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

#: Version 2 (fitted; the default): the era's mating (``"ukb_parents"``: ONS family sizes of the
#: participants' mothers' cohorts; multi-partner fertility as the 1970 cohort's times
#: ``mpf_scale``) and age-specific participation (design ``"ukb_like_families_v2"``).
UKB_LIKE_V2: dict = {
    "partners": "ukb_parents",
    "offspring": "ukb_parents",
    "mpf_scale": 0.25,
    "age_assortment": 0.9,
    "birth_years": {"method": "forward", "couple_sd": 4.3},
    "generations": 10,
    "design": "ukb_like_families_v2",
    # cohort members per individual of one generation (measured with the fitted design)
    "yield": 0.0365,
}

#: The recipes by version.
UKB_LIKE_VERSIONS: dict = {1: UKB_LIKE, 2: UKB_LIKE_V2}

#: The version used when none is given.
DEFAULT_VERSION: int = 2


def ukb_like_recipe(version: int = DEFAULT_VERSION) -> dict:
    """The recipe dict of ``version`` (`UKB_LIKE_VERSIONS`)."""
    if version not in UKB_LIKE_VERSIONS:
        raise ValueError(f"unknown UK Biobank-like recipe version {version!r}; "
                         f"available: {sorted(UKB_LIKE_VERSIONS)}")
    return UKB_LIKE_VERSIONS[version]


def ukb_like_mating(assortment=None, *, version: int = DEFAULT_VERSION,
                    mpf_scale: float | None = None):
    """The recipe's `Mating`. ``assortment`` replaces the age matching (keep ``"age"`` in its
    index, e.g. ``Assortment(r=0.9, on={"age": 1.0, "edu": 0.5})``, or the birth-year spread
    and couple ages change). ``mpf_scale`` (version 2 only) overrides the recipe's scale of
    multi-partner fertility; the offspring pmf is derived for the resulting partner curve."""
    from ..mating import Assortment, Mating, Offspring, Partners

    rec = ukb_like_recipe(version)
    if assortment is None:
        assortment = Assortment(r=rec["age_assortment"], on="age")
    if rec["partners"] == "ukb_parents" and mpf_scale is None:
        return Mating(partners=Partners.preset("ukb_parents"),
                      offspring=Offspring.preset("ukb_parents"), assortment=assortment)
    if rec["partners"] == "ukb_parents":
        from ..mating.presets import derive_ukb_parents_offspring_pmf, ukb_parents_q

        q = ukb_parents_q(mpf_scale)
        return Mating(partners=Partners(q=q),
                      offspring=Offspring.pmf(derive_ukb_parents_offspring_pmf(q)),
                      assortment=assortment)
    if mpf_scale is not None:
        raise ValueError(f"mpf_scale applies to version 2, not {version}")
    return Mating(partners=Partners.preset(rec["partners"]),
                  offspring=Offspring.preset(rec["offspring"]), assortment=assortment)


def ukb_like_birth_years(version: int = DEFAULT_VERSION):
    """The recipe's `BirthYearModel` (drawn during the run)."""
    from ..population import BirthYearModel

    return BirthYearModel(**ukb_like_recipe(version)["birth_years"])


def ukb_like_population(n_cohort: int = 10_000, *, genome=None, seed: int | None = None,
                        traits=None, generations: int | None = None, mating=None,
                        run: bool = True, version: int = DEFAULT_VERSION, **kwargs):
    """A `Population` sized and set up for a UK Biobank-like cohort of about ``n_cohort``.

    Parameters
    ----------
    n_cohort : int
        Cohort size wanted; each generation has ``ceil(n_cohort / yield)`` individuals (the
        recipe's ``"yield"``; the cohort's size varies by about 1% between seeds).
    genome : GenomeMap, optional
        Default ``GenomeMap.human_like(10_000)`` (22 autosomes, 35.6 Morgans: realistic spread
        of realized kinship, which moves pairs across KING's degree bounds).
    seed, traits : optional
        Passed to `Population`.
    generations : int, optional
        Default the recipe's ``"generations"``.
    mating : Mating, optional
        Default `ukb_like_mating(version=version)`.
    run : bool
        Run the generations (default); False returns the founders only.
    version : int
        Recipe version (`UKB_LIKE_VERSIONS`): 2 (the default, `DEFAULT_VERSION`, `UKB_LIKE_V2`)
        or 1 (`UKB_LIKE`).
    **kwargs
        Passed to `Population` (``storage``, ``keep_genotypes``, ...).
    """
    import popstatgensim as psg

    rec = ukb_like_recipe(version)
    n = int(math.ceil(n_cohort / rec["yield"]))
    n += n % 2
    genome = psg.GenomeMap.human_like(10_000) if genome is None else genome
    pop = psg.Population(genome=genome, founders=psg.founders.Independent(n=n), traits=traits,
                         mating=ukb_like_mating(version=version) if mating is None else mating,
                         seed=seed, birth_years=ukb_like_birth_years(version), **kwargs)
    if run:
        pop.run(rec["generations"] if generations is None else generations)
    return pop


def ukb_like_cohort(n_cohort: int = 10_000, *, pop=None, seed: int | None = None,
                    sampling_seed: int | None = None, version: int = DEFAULT_VERSION,
                    **kwargs) -> SampledCohort:
    """Simulate a population (`ukb_like_population`, unless ``pop`` is given) and recruit a UK
    Biobank-like cohort from it with the recipe's design (version 2, the default: ``"ukb_like_families_v2"``;
    version 1: ``"ukb_like_families"``).

    ``kwargs`` go to `ukb_like_population`. Tabulate the result with
    ``family_structure(result.cohort)`` and compare with ``.compare()``. A ``pop`` given here
    should come from the same version's recipe (the design was fitted to it).
    """
    rec = ukb_like_recipe(version)
    if pop is None:
        pop = ukb_like_population(n_cohort, seed=seed, version=version, **kwargs)
    elif kwargs:
        raise TypeError("population arguments given together with pop=")
    return sample_cohort(pop, SamplingDesign.preset(rec["design"]), seed=sampling_seed)

