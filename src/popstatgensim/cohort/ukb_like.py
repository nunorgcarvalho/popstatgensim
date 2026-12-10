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

**Versions.** ``version=3`` (the default since 2026-12-09, `UKB_LIKE_V3`; see below).
``version=2`` (`UKB_LIKE_V2`, the default until then) replaces the 1970-cohort mating of the
recipe above with the ``"ukb_parents"`` era recipe (the parents of participants, born about 1900-1945: ONS completed
family size of the mothers' cohorts and multi-partner fertility at 0.25 times the 1970
cohort's, fitted to UK Biobank's second-degree pairs), and
recruits with age-specific participation (UK Biobank's birth-year deciles) under the
``"ukb_like_families_v2"`` design. ``version=1`` (`UKB_LIKE`, the recipe described above) stays
available and unchanged. ``version=3`` (`UKB_LIKE_V3`) adds identical and fraternal twins
(`mating.Twins`), puts the population on a map of Britain's extent where adults settle near
their birthplace and families move between the births of their children (`population.Dispersal`
kernels, fitted to UK Biobank's parent-offspring and full-sibling birthplace distances), and
recruits by distance to UK Biobank's 22 assessment centers (`UKBLikeDesign`,
on the stage language of `cohort.ascertainment`), so relatives are recruited at the same
center about as often as in UK Biobank. See ``docs/architecture/ukb_like_cohort.md``.
"""

from __future__ import annotations

import math

from typing import Literal

from ..core.spec import Spec
from .ascertainment import (Ascertainment, AtRisk, Base, Match, Places, RelativesIn,
                            Shared, Stage)
from .sampling import SampledCohort, SamplingDesign, sample_cohort

__all__ = ["UKB_LIKE", "UKB_LIKE_V2", "UKB_LIKE_V3", "UKB_LIKE_VERSIONS", "DEFAULT_VERSION",
           "UKB_CENTERS", "UKB_CENTER_PARTICIPANTS", "UKB_REACH_KM", "UKBLikeDesign",
           "ukb_like_recipe", "ukb_like_mating", "ukb_like_birth_years", "ukb_like_structure",
           "ukb_like_design", "ukb_like_population", "ukb_like_cohort", "ukb_like_centers",
           "UNIFORM_MAP", "founder_deme_map"]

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

#: UK Biobank's 22 assessment centers (Data-Field 54) as points on the version-3 map: British
#: National Grid coordinates (easting, northing) in kilometers, from UK Biobank's own resource
#: 11002 "Assessment centre grid co-ordinates" (``UKB_assessmentcentres_coords.txt``, published
#: in 100 m units, divided by 10 here; https://biobank.ctsu.ox.ac.uk/crystal/refer.cgi?id=11002).
#: The "Stockport" entry is the file's "Stockport Pilot". The order is the code of each center
#: in the design's ``center`` variable (0, 1, ...).
UKB_CENTERS: dict[str, tuple[float, float]] = {
    "Stockport": (377.0, 388.0), "Manchester": (383.7, 396.5), "Oxford": (451.1, 206.0),
    "Cardiff": (317.5, 179.3), "Glasgow": (259.0, 666.1), "Edinburgh": (325.4, 674.0),
    "Stoke": (388.5, 347.5), "Reading": (471.4, 173.6), "Bury": (380.6, 410.6),
    "Newcastle": (424.6, 563.9), "Leeds": (430.0, 433.6), "Bristol": (359.0, 173.1),
    "Barts": (532.0, 182.0), "Nottingham": (457.2, 339.3), "Sheffield": (435.2, 387.6),
    "Liverpool": (334.7, 390.6), "Middlesbrough": (449.5, 520.3), "Hounslow": (513.0, 175.4),
    "Croydon": (532.5, 165.7), "Birmingham": (406.9, 286.9), "Swansea": (265.2, 192.3),
    "Wrexham": (333.5, 350.4),
}

#: Participants per assessment center (Data-Field 54, baseline visit, after withdrawals:
#: 501,939 in all), in the order of `UKB_CENTERS`.
UKB_CENTER_PARTICIPANTS: dict[str, int] = {
    "Stockport": 3_786, "Manchester": 13_927, "Oxford": 14_042, "Cardiff": 17_875,
    "Glasgow": 18_630, "Edinburgh": 17_184, "Stoke": 19_409, "Reading": 29_358,
    "Bury": 28_282, "Newcastle": 36_968, "Leeds": 44_148, "Bristol": 42_952, "Barts": 12_554,
    "Nottingham": 33_840, "Sheffield": 30_362, "Liverpool": 32_777, "Middlesbrough": 21_270,
    "Hounslow": 28_839, "Croydon": 27_336, "Birmingham": 25_471, "Swansea": 2_280,
    "Wrexham": 649,
}

#: Invitations went to people living within about 25 miles (40.2 km) of a center.
UKB_REACH_KM: float = 40.2

#: Version 3: version 2's mating with a lower multi-partner scale (0.1) and twins, on a map of
#: Britain's extent where people settle near where they were born and families move between
#: births (`Dispersal` kernels fitted to the birthplace distances of UK Biobank's parent-offspring
#: and full-sibling pairs), recruited by distance to the 22 assessment centers (design
#: `UKBLikeDesign`).
UKB_LIKE_V3: dict = {
    "partners": "ukb_parents",
    "offspring": "ukb_parents",
    # multi-partner fertility as the 1970 cohort's times 0.1 (version 2: 0.25): with relatives
    # living near participants, fewer half siblings give UK Biobank's second-degree pairs
    "mpf_scale": 0.1,
    "age_assortment": 0.9,
    "birth_years": {"method": "forward", "couple_sd": 4.3},
    "generations": 10,
    # twin births per child with an unpaired younger sibling (fitted to UK Biobank's 2.27%
    # reporting a multiple birth, a third of twin births identical)
    "twins": {"mz": 0.0063, "dz": 0.0127},
    # where people live: Great Britain's population in 1975 on the British National Grid, 20 km
    # cells (`population.maps`, "gb_1975_20km": easting 0-660 km, northing 0-1220 km), each cell
    # with offspring in proportion to its people; cells that would get fewer than 50 per
    # generation get none (until 2026-12-09: `UNIFORM_MAP`, a uniform rectangle)
    "map": {"density": "gb_1975_20km", "min_size": 50},
    # adults: stay in the birth cell, else move locally (by distance and the destination's size,
    # balanced so each cell keeps its people) or anywhere (by size); with the family moves
    # below, fitted to UK Biobank's parent-offspring birthplace distances
    "dispersal": {"stay": 0.85, "scale": 25.4, "long": 0.08, "balance": True},
    # families move between the births of their children (same kernel form; per gap between
    # births), fitted to UK Biobank's full siblings born apart (13.7% over 20 km, 6.7% over
    # 100 km): siblings are born, and so live, apart (D-0117)
    "family_moves": {"stay": 0.90, "scale": 25.4, "long": 0.06, "balance": True},
    # births per cell fixed (`Structure.births`). "unions" gives one population's sibship sizes
    # (2.32 full siblings per person against 2.39-2.41) but did not cut the cohort's full-sibling
    # excess when refitted (docs/architecture/ukb_like_cohort.md, "Births per cell")
    "births": "fixed",
    "design": {},
    # cohort members per individual of one generation (measured with the fitted design)
    "yield": 0.0272,
}

#: The recipes by version.
UKB_LIKE_VERSIONS: dict = {1: UKB_LIKE, 2: UKB_LIKE_V2, 3: UKB_LIKE_V3}

#: The version used when none is given.
DEFAULT_VERSION: int = 3


def ukb_like_recipe(version: int = DEFAULT_VERSION) -> dict:
    """The recipe dict of ``version`` (`UKB_LIKE_VERSIONS`)."""
    if version not in UKB_LIKE_VERSIONS:
        raise ValueError(f"unknown UK Biobank-like recipe version {version!r}; "
                         f"available: {sorted(UKB_LIKE_VERSIONS)}")
    return UKB_LIKE_VERSIONS[version]


def ukb_like_mating(assortment=None, *, version: int = DEFAULT_VERSION,
                    mpf_scale: float | None = None, twins=None):
    """The recipe's `Mating`. ``assortment`` replaces the age matching (keep ``"age"`` in its
    index, e.g. ``Assortment(r=0.9, on={"age": 1.0, "edu": 0.5})``, or the birth-year spread
    and couple ages change). ``mpf_scale`` (versions 2 and 3) overrides the recipe's scale of
    multi-partner fertility; the offspring pmf is derived for the resulting partner curve.
    ``twins`` (a `Twins`) replaces the recipe's twin births (version 3 has them)."""
    from ..mating import Assortment, Mating, Offspring, Partners, Twins

    rec = ukb_like_recipe(version)
    if assortment is None:
        assortment = Assortment(r=rec["age_assortment"], on="age")
    if twins is None and rec.get("twins"):
        twins = Twins(**rec["twins"])
    if rec["partners"] == "ukb_parents":
        from ..mating.presets import UKB_PARENTS_MPF_SCALE

        if mpf_scale is None and rec.get("mpf_scale", UKB_PARENTS_MPF_SCALE) != \
                UKB_PARENTS_MPF_SCALE:
            mpf_scale = rec["mpf_scale"]
    if rec["partners"] == "ukb_parents" and mpf_scale is None:
        return Mating(partners=Partners.preset("ukb_parents"),
                      offspring=Offspring.preset("ukb_parents"), assortment=assortment,
                      twins=twins)
    if rec["partners"] == "ukb_parents":
        from ..mating.presets import derive_ukb_parents_offspring_pmf, ukb_parents_q

        q = ukb_parents_q(mpf_scale)
        return Mating(partners=Partners(q=q),
                      offspring=Offspring.pmf(derive_ukb_parents_offspring_pmf(q)),
                      assortment=assortment, twins=twins)
    if mpf_scale is not None:
        raise ValueError(f"mpf_scale applies to versions 2 and 3, not {version}")
    return Mating(partners=Partners.preset(rec["partners"]),
                  offspring=Offspring.preset(rec["offspring"]), assortment=assortment,
                  twins=twins)


def ukb_like_birth_years(version: int = DEFAULT_VERSION):
    """The recipe's `BirthYearModel` (drawn during the run)."""
    from ..population import BirthYearModel

    return BirthYearModel(**ukb_like_recipe(version)["birth_years"])


#: A null map: a uniformly populated rectangle of 20 x 30 cells of 20 km from (200, 120) km on the
#: British National Grid, covering the 22 centers (version 3's map until 2026-12-09). Use it
#: (``ukb_like_structure(..., map=UNIFORM_MAP)``) to separate what the real population density
#: does from what recruitment does.
UNIFORM_MAP: dict = {"nx": 20, "ny": 30, "cell": 20.0, "origin": (200.0, 120.0)}


def ukb_like_structure(n_per_generation: int, version: int = 3, *, dispersal=None,
                       births=None, family_moves=..., map=None):
    """The recipe's map (version 3): `Structure.map` of ``n_per_generation`` offspring per
    generation spread evenly over the cells, with the recipe's `Dispersal` kernel (or
    ``dispersal``, a `Dispersal` or its keyword dict), the recipe's births per cell
    (``"births"``, or ``births``: ``"fixed"``, ``"adults"`` or ``"unions"``; `Structure`) and the
    recipe's moves of families between births (``"family_moves"``, or ``family_moves``: a
    `Dispersal`, its keyword dict, or None for none).

    The recipe's ``"map"`` (or ``map``) is either a population grid, ``{"density": <name in
    population.maps.POPULATION_GRIDS>, "min_size": m}``: the grid's cells with people, each
    with offspring in proportion to its people (cells that would get fewer than ``m`` get none;
    `PopulationGrid.sizes`), or a uniform rectangle ``{"nx", "ny", "cell", "origin"}`` (e.g.
    `UNIFORM_MAP`), the same number in every cell."""
    from ..population.structure import Dispersal, Structure

    rec = ukb_like_recipe(version)
    if "map" not in rec:
        raise ValueError(f"version {version} has no map")
    m = rec["map"] if map is None else map
    d = rec["dispersal"] if dispersal is None else dispersal
    d = d if isinstance(d, Dispersal) else Dispersal(**d)
    b = rec.get("births", "fixed") if births is None else births
    fm = rec.get("family_moves") if family_moves is ... else family_moves
    if fm is not None and not isinstance(fm, Dispersal):
        fm = Dispersal(**fm)
    if "density" in m:
        from ..population.maps import population_grid

        g = population_grid(m["density"])
        sizes = g.sizes(int(n_per_generation), int(m.get("min_size", 0)))
        return Structure.map(g.nx, g.ny, sizes.tolist(), g.cell, d, origin=g.origin, births=b,
                             family_moves=fm, drop_empty=True)
    return Structure.map(m["nx"], m["ny"], float(n_per_generation), m["cell"], d,
                         origin=m["origin"], births=b, family_moves=fm)


def founder_deme_map(structure):
    """(1, D) founders' deme map of a map structure: founders spread over the demes in
    proportion to their sizes (evenly on a uniform map)."""
    import numpy as np

    w = np.asarray(structure.sizes, dtype=np.float64)
    return (w / w.sum())[None, :]


class UKBLikeDesign(Spec):
    """The recruitment of `cohort.ukb_like` version 3: eligibility by birth year, reach by
    distance to an assessment center, taking part, and family-based referral. Compiles to an
    `Ascertainment` (`to_ascertainment`) with the stages

    * ``eligible``: born in ``birth_window``;
    * ``reach`` (a filter): living (`Population.positions`, ``at="home"``, after a later move
      with probability ``move`` over a mean distance ``move_scale``: `Places`) within
      ``reach_km`` of the nearest center of ``centers`` (the ``center`` and
      ``center_distance`` variables);
    * ``base``: taking part, at the marginal rate ``fraction`` of those reached (``log`` link),
      with ``match`` terms that give the participants UK Biobank's shares by center
      (``center_shares``), birth-year deciles (``year_quantiles``) and female share
      (``female_share``), and a shared effect by nuclear family and center (``family_sd``: a
      family living near one center takes part together more often than its members would
      alone; relatives near different centers share nothing);
    * ``relatives``: referral (``noisy_or``) of parents and children (``enrich_parent_offspring``),
      full siblings (``enrich_siblings``) and twins (``enrich_twins``, on top of being full
      siblings) of a participant, among those reached;
    * ``mates``: referral of the mates of a participant (``enrich_mates``), among those reached.

    The knobs are fields, so `calibration.calibrate_design` fits them like a `SamplingDesign`'s.
    """

    name: str = "ukb_like_v3"
    birth_window: tuple[int, int] = (1937, 1970)
    reach_km: float = UKB_REACH_KM
    centers: dict[str, tuple[float, float]] | None = None   # default UKB_CENTERS
    at: Literal["home", "birth"] = "home"
    move: float = 0.04946
    move_scale: float = 80.0
    fraction: float = 0.02869
    family_sd: float = 0.0
    enrich_siblings: float = 0.0008183
    enrich_parent_offspring: float = 0.01249
    enrich_twins: float = 0.02946
    enrich_mates: float = 0.2897
    center_shares: dict[str, float] | None = None    # default UKB_CENTER_PARTICIPANTS shares
    year_quantiles: tuple[float, ...] | None = (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956,
                                                1960, 1964, 1971)
    female_share: float | None = 0.544

    def validate(self) -> None:
        if self.centers is None:
            object.__setattr__(self, "centers", dict(UKB_CENTERS))
        if self.center_shares is None and self.centers == UKB_CENTERS:
            tot = sum(UKB_CENTER_PARTICIPANTS.values())
            object.__setattr__(self, "center_shares",
                               {k: v / tot for k, v in UKB_CENTER_PARTICIPANTS.items()})
        if self.center_shares is not None and set(self.center_shares) - set(self.centers):
            raise ValueError("center_shares names centers not in centers")
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {self.fraction}")
        for k in ("enrich_siblings", "enrich_parent_offspring", "enrich_twins", "enrich_mates"):
            if not 0.0 <= getattr(self, k) <= 1.0:
                raise ValueError(f"{k} must be in [0, 1], got {getattr(self, k)}")
        if self.family_sd < 0:
            raise ValueError(f"family_sd must be >= 0, got {self.family_sd}")
        if not 0.0 <= self.move <= 1.0 or self.move_scale <= 0:
            raise ValueError("move must be a probability and move_scale > 0")
        if self.reach_km <= 0:
            raise ValueError(f"reach_km must be > 0, got {self.reach_km}")
        if self.female_share is not None and not 0.0 < self.female_share < 1.0:
            raise ValueError(f"female_share must be in (0, 1), got {self.female_share}")

    @property
    def places(self) -> Places:
        return Places(points={k: tuple(v) for k, v in self.centers.items()}, at=self.at,
                      move=self.move, move_scale=self.move_scale if self.move else 0.0)

    def to_ascertainment(self) -> Ascertainment:
        """This design in the stage language (see the class notes)."""
        names = list(self.centers)
        terms = []
        if self.center_shares:   # {}: participants per center follow the population reached
            terms.append(Match(on="center", table={str(names.index(k)): float(v)
                                                   for k, v in self.center_shares.items()}))
        if self.year_quantiles is not None:
            terms.append(Match(on="birth_year", quantiles=self.year_quantiles))
        if self.female_share is not None:
            terms.append(Match(on="sex", table={"female": self.female_share,
                                                "male": 1.0 - self.female_share}))
        shared = (() if self.family_sd <= 0 else
                  (Shared(by=("nuclear_family", "center"), sd=float(self.family_sd)),))
        stages = [
            Stage(name="eligible", at_risk=AtRisk(birth_year=self.birth_window)),
            Stage(name="reach", at_risk=AtRisk(stage="eligible", attribute={
                "center_distance": (None, float(self.reach_km))})),
            Stage(name="base", at_risk=AtRisk(stage="reach"), link="log",
                  base=Base(rate=self.fraction), terms=tuple(terms), shared=shared),
            Stage(name="relatives", link="noisy_or",
                  at_risk=AtRisk(stage="reach", relative_of="base",
                                 relations=("parent_offspring", "full_siblings", "twins")),
                  terms=(RelativesIn(relation="parent_offspring",
                                     prob=self.enrich_parent_offspring),
                         RelativesIn(relation="full_siblings", prob=self.enrich_siblings),
                         RelativesIn(relation="twins", prob=self.enrich_twins))),
            Stage(name="mates", link="noisy_or",
                  at_risk=AtRisk(stage="reach", relative_of=("base", "relatives"),
                                 relations="mates"),
                  terms=(RelativesIn(relation="mates", prob=self.enrich_mates),)),
        ]
        return Ascertainment(name=self.name, stages=tuple(stages),
                             sample=("base", "relatives", "mates"),
                             places={"center": self.places})


def ukb_like_design(version: int = DEFAULT_VERSION, **overrides):
    """The recipe's fitted design: a `SamplingDesign` preset (versions 1 and 2) or a
    `UKBLikeDesign` (version 3), with any field overridden."""
    rec = ukb_like_recipe(version)
    if isinstance(rec["design"], str):
        return SamplingDesign.preset(rec["design"], **overrides)
    return UKBLikeDesign(**{**rec["design"], **overrides})


def ukb_like_centers(pop, idx, design=None):
    """(center code, distance to it) of the individuals ``idx`` under a version-3 design (default
    `ukb_like_design(3)`): the nearest of the design's centers to where each lives."""
    import numpy as np

    design = ukb_like_design(3) if design is None else design
    pl = design.places
    idx = np.asarray(idx, dtype=np.int64)
    return pl.nearest(pl.moved(pop.positions(idx, at=pl.at), idx, "center"))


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
        Recipe version (`UKB_LIKE_VERSIONS`): 3 (the default, `DEFAULT_VERSION`, `UKB_LIKE_V3`:
        twins, and the map of `ukb_like_structure` with founders spread over its cells in
        proportion to their sizes), 2 (`UKB_LIKE_V2`) or 1 (`UKB_LIKE`).
    **kwargs
        Passed to `Population` (``storage``, ``keep_genotypes``, ...).
    """
    import numpy as np

    import popstatgensim as psg

    rec = ukb_like_recipe(version)
    n = int(math.ceil(n_cohort / rec["yield"]))
    n += n % 2
    genome = psg.GenomeMap.human_like(10_000) if genome is None else genome
    if "map" in rec and "structure" not in kwargs:
        S = ukb_like_structure(n, version)
        kwargs = {**kwargs, "structure": S, "deme_map": founder_deme_map(S)}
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
    Biobank-like cohort from it with the recipe's design (`ukb_like_design`: version 2, the
    default, ``"ukb_like_families_v2"``; version 1 ``"ukb_like_families"``; version 3 a
    `UKBLikeDesign`).

    ``kwargs`` go to `ukb_like_population`. Tabulate the result with
    ``family_structure(result.cohort)`` and compare with ``.compare()``. A ``pop`` given here
    should come from the same version's recipe (the design was fitted to it).
    """
    if pop is None:
        pop = ukb_like_population(n_cohort, seed=seed, version=version, **kwargs)
    elif kwargs:
        raise TypeError("population arguments given together with pop=")
    return sample_cohort(pop, ukb_like_design(version), seed=sampling_seed)
