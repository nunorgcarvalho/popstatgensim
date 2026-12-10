"""Small UK Biobank-like populations for tests, through the profiles (``simulation:ukb_like@k``).

`ukb_population` sizes the population from a cohort size and the version's yield, like the
profile, with optional fewer generations (an override of the population profile: the build
record says ``+mods``).
"""

from __future__ import annotations

from popstatgensim import profiles


def ukb_simulation(version: int, *, generations: int | None = None, **population):
    """``simulation:ukb_like@<version>``, with ``generations`` and other population parameters
    changed."""
    sim = profiles.simulation(f"ukb_like@{version}")
    changes = dict(population)
    if generations is not None:
        changes["generations"] = generations
    return sim.modify(population=changes) if changes else sim


def ukb_population(n_cohort: int, *, version: int, seed: int, genome,
                   generations: int | None = None, run: bool = True, **slots):
    """The population of ``simulation:ukb_like@<version>`` for a cohort of about ``n_cohort``,
    with population seed ``seed`` and the slots given (``genome``, ``traits``, ``storage``,
    ...)."""
    sim = ukb_simulation(version, generations=generations)
    return sim.population(n_cohort, population_seed=seed, genome=genome, run=run, **slots)


def ukb_sampling_design(version: int):
    """The design of ``ascertainment:ukb_like@<version>`` (1 or 2: the ``window`` family) as a
    `SamplingDesign` (the knobs `calibrate_design` and ``replace`` work on)."""
    from popstatgensim.cohort.sampling import SamplingDesign

    fam = profiles.ascertainment(f"ukb_like@{version}").family
    fields = {k: v for k, v in fam.to_dict().items() if k != "kind"}
    return SamplingDesign(name="window", **fields)
