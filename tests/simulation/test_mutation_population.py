"""De novo mutation in a `Population` (``mutation_rate``)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import same_population, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.io import load_population, save_population


def test_rate_zero_is_the_population_without_mutation():
    kw = dict(n=150, sites=400, traits=simple_arch(n_causal=50), generations=3, seed=4)
    base = small_population(**kw)
    zero = small_population(mutation_rate=0.0, **kw)
    same_population(base, zero)
    assert not zero.genome.has_mutations
    assert zero.genome.mutations(1) is None
    assert "mutation_rate" not in zero.spec()
    assert zero.spec() == base.spec()


def test_zero_rate_draws_nothing(monkeypatch):
    asked = []
    real = psg.Streams.get

    def spy(self, name, *key):
        asked.append(name)
        return real(self, name, *key)

    monkeypatch.setattr(psg.Streams, "get", spy)
    small_population(n=60, sites=200, generations=2, mutation_rate=0.0)
    assert "mutation" not in asked


@pytest.mark.parametrize("storage", ["mosaic", "dense"])
def test_positive_rate_mutates_and_is_reproducible(storage, tmp_path):
    kw = dict(n=120, sites=500, traits=simple_arch(n_causal=50), generations=3, seed=5,
              storage=storage)
    base = small_population(**kw)
    mut = small_population(mutation_rate=0.01, **kw)
    assert mut.genome.has_mutations
    # same pedigree; different genomes
    assert np.array_equal(base.individuals.mother, mut.individuals.mother)
    last = mut.individuals.generation_slice(-1)
    diff = base.genome.haplotypes(last) != mut.genome.haplotypes(last)
    assert diff.any()
    # rebuilt from its spec, and saved and loaded
    spec = mut.spec()
    assert spec["mutation_rate"] == 0.01
    same_population(mut, psg.Population.from_spec(spec))
    save_population(mut, tmp_path / "p")
    back = load_population(tmp_path / "p")
    keep = [g for g in range(mut.n_generations) if mut.genome.has_genotypes(
        mut.individuals.generation_slice(g))]
    for g in keep:
        rows = mut.individuals.generation_slice(g)
        assert np.array_equal(back.genome.genotypes(rows), mut.genome.genotypes(rows))
    assert back.genome.mutations(2) == mut.genome.mutations(2)
    assert back.spec() == spec
    back.run(1)
    mut.run(1)
    last = mut.individuals.generation_slice(-1)
    assert np.array_equal(back.genome.genotypes(last), mut.genome.genotypes(last))


def test_redraw_founders_keeps_the_mutations():
    pop = small_population(n=80, sites=300, demes=1, generations=2, seed=6, mutation_rate=0.02,
                           storage_options={"mosaic_cache": 10})
    new = pop.redraw_founders(1)
    for g in (1, 2):
        assert new.genome.mutations(g) == pop.genome.mutations(g)


def test_mosaic_store_switches_to_tick_resolution_and_refuses_site():
    genome = psg.GenomeMap.uniform(40, n_chrom=1, morgans=40.0)       # site resolution by default
    founders = psg.founders.Independent(n=20)
    pop = psg.Population(genome=genome, founders=founders, seed=1, mutation_rate=0.01)
    assert pop.genome.resolution == "tick"
    plain = psg.Population(genome=genome, founders=founders, seed=1)
    assert plain.genome.resolution == "site"
    pop.run(2)
    plain.run(2)
    with pytest.raises(ValueError, match="tick resolution"):
        psg.Population(genome=genome, founders=founders, seed=1, mutation_rate=0.01,
                       storage_options={"resolution": "site"})


def test_per_site_rates():
    genome = psg.GenomeMap.uniform(200, n_chrom=2, morgans=2.0)
    rate = np.zeros(200)
    rate[50:100] = 0.05
    pop = psg.Population(genome=genome, founders=psg.founders.Independent(n=100), seed=2,
                         mutation_rate=rate)
    pop.run(2)
    sites = np.concatenate([pop.genome.mutations(g).sites for g in (1, 2)])
    assert sites.size and sites.min() >= 50 and sites.max() < 100
    assert len(pop.spec()["mutation_rate"]) == 200


def test_allele_frequency_moves_toward_one_half():
    """E[p_t] = 1/2 + (p_0 - 1/2)(1 - 2 nu)^t under the symmetric flip (drift is a martingale)."""
    n, m, nu, T = 1000, 400, 0.05, 4
    genome = psg.GenomeMap.uniform(m, n_chrom=4, morgans=4.0)
    founders = psg.founders.FromArrays(haplotypes=np.zeros((2 * n, m), dtype=np.int8))
    pop = psg.Population(genome=genome, founders=founders, seed=3, mutation_rate=nu,
                         keep_genotypes="all")
    pop.run(T)
    for t in range(1, T + 1):
        p = pop.genome.genotypes(pop.individuals.generation_slice(t)).mean(axis=0) / 2
        expect = 0.5 - 0.5 * (1 - 2 * nu) ** t
        # sites are nearly independent across 4 chromosomes; generous bound on the mean
        se = np.sqrt(expect * (1 - expect) * (1 / (2 * n) * t + 1 / (2 * n)) / m) * 3
        assert abs(p.mean() - expect) < 6 * se, (t, p.mean(), expect)
