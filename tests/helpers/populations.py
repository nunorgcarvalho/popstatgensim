"""Small `Population` builders shared by the simulation and cohort tests."""

from __future__ import annotations

import numpy as np

import popstatgensim as psg


def falconer_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("falconer") is not None


def simple_arch(var_a: float = 0.5, var_e: float = 0.5, n_causal=200, name: str = "y"):
    arch = psg.Architecture()
    arch.trait(name, psg.Additive(var=var_a, n_causal=n_causal), psg.Noise(var=var_e))
    return arch


def rich_arch():
    """Two interacting traits exercising every orchestrator path: parental genetic effects,
    vertical transmission, family and deme groups, a causal effect between traits."""
    arch = psg.Architecture()
    arch.trait("edu", psg.Additive(var=0.4, n_causal=150), psg.ParentalGenetic(var=0.05, n_causal=150),
               psg.Transmission(source="edu", coef=0.15), psg.Group(by="sibship", var=0.1),
               psg.Group(by="deme", var=0.05), psg.Noise(var=0.3))
    arch.trait("income", psg.Additive(var=0.2, n_causal=100), psg.Causal(source="edu", coef=0.3),
               psg.Noise(var=0.6))
    arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
    return arch


def small_population(*, n: int = 200, sites: int = 600, n_chrom: int = 2, demes: int = 2,
                     traits=None, mating=None, structure="islands", seed: int = 1,
                     storage: str = "auto", storage_options=None, generations: int = 0,
                     linked: bool = True, fst: float = 0.05, **options):
    """``demes`` islands of ``n`` founders each (one deme: `Independent`), a matching
    structure without migration (``structure="islands"``), or ``structure`` as given; other
    keywords go to `Population`."""
    genome = (psg.GenomeMap.uniform(sites, n_chrom=n_chrom, morgans=float(n_chrom)) if linked
              else psg.GenomeMap.unlinked_sites(sites))
    if demes == 1:
        founders = psg.founders.Independent(n=n)
    else:
        founders = psg.founders.Structured.islands(demes, n=n, fst=fst)
    if structure == "islands":
        structure = psg.Structure.islands(demes, n=n, m=0.0) if demes > 1 else None
    pop = psg.Population(genome=genome, founders=founders, traits=traits, mating=mating,
                         structure=structure, seed=seed, storage=storage,
                         storage_options=storage_options, **options)
    if generations:
        pop.run(generations)
    return pop


def same_population(a, b, genotypes: bool = True) -> None:
    """Assert two populations are identical: tables, unions, trait values, genotypes."""
    ia, ib = a.individuals, b.individuals
    for col in ("generation", "sex", "mother", "father", "union", "deme"):
        np.testing.assert_array_equal(getattr(ia, col), getattr(ib, col), err_msg=col)
    assert set(ia.attrs) == set(ib.attrs)
    for name in ia.attrs:
        np.testing.assert_array_equal(ia.attrs[name], ib.attrs[name], err_msg=name)
    for col in ("mother", "father", "generation", "n_offspring", "round"):
        np.testing.assert_array_equal(getattr(a.unions, col), getattr(b.unions, col), err_msg=col)
    assert a.values.traits() == b.values.traits()
    for t in a.values.traits():
        np.testing.assert_array_equal(a.values.get(t), b.values.get(t), err_msg=t)
        for c in a.values.components(t):
            np.testing.assert_array_equal(a.values.get(t, c), b.values.get(t, c), err_msg=f"{t}.{c}")
    if genotypes:
        for g in range(a.n_generations):
            rows = ia.generation_slice(g)
            if a.genome.has_genotypes(rows) and b.genome.has_genotypes(rows):
                np.testing.assert_array_equal(a.genome.haplotypes(rows), b.genome.haplotypes(rows))
