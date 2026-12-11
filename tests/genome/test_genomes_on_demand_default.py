"""Genomes on demand are the package default (``lazy_founders=True``, ``compose="auto"``) and give
the same genotypes as the eager store (``lazy_founders=False``, ``compose="eager"``)."""

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import profiles
from popstatgensim.core.errors import MissingDataError
from popstatgensim.founders.lazy import LazyFounderHaplotypes
from popstatgensim.genome import GenomeMap

EAGER = {"lazy_founders": False, "compose": "eager"}


def test_defaults_are_on_demand():
    pop = psg.Population(genome=GenomeMap.human_like(300, n_chrom=2),
                         founders=psg.founders.Independent(n=40), seed=1)
    assert isinstance(pop.founders.haplotypes, LazyFounderHaplotypes)
    assert pop.genome.compose == "auto"
    eager = psg.Population(genome=GenomeMap.human_like(300, n_chrom=2),
                           founders=psg.founders.Independent(n=40), seed=1,
                           storage_options=EAGER)
    assert not isinstance(eager.founders.haplotypes, LazyFounderHaplotypes)
    assert eager.genome.compose == "eager"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_forward_run_equals_eager(seed):
    """A forward run with a trait and assortment: values and every genotype agree."""
    def run(opts):
        arch = psg.Architecture()
        arch.trait("y", psg.Additive(var=0.4, n_causal=40), psg.Noise(var=0.6))
        pop = psg.Population(genome=psg.GenomeMap.human_like(600, n_chrom=3),
                             founders=psg.founders.Structured.islands(2, 60, 0.1), traits=arch,
                             mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)),
                             storage_options=opts, seed=seed)
        pop.run(4)
        return pop

    a, b = run(None), run(EAGER)
    ind = np.arange(a.individuals.n)
    np.testing.assert_array_equal(np.asarray(a.values.get("y")), np.asarray(b.values.get("y")))
    np.testing.assert_array_equal(a.genome.genotypes(ind), b.genome.genotypes(ind))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ukb_like_cohort_equals_eager(seed):
    """The UK-like recipe (realistic ``Copying`` founders): the cohort and its genotypes agree."""
    out = []
    for opts in (None, EAGER):
        sc = profiles.simulation("ukb_like@4").cohort(
            500, population_seed=seed, sampling_seed=seed + 10, storage_options=opts,
            genome=GenomeMap.human_like(300))
        idx = np.asarray(sc.cohort.idx)
        out.append((idx, sc.cohort.pop.genome.genotypes(idx)))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])


def test_dense_cohort_from_dropped_generation_fails_early():
    """The dense store keeps the latest generations only; a cohort drawn from an older one is
    refused when sampled, with advice (not when its genotypes are first read)."""
    with pytest.raises(MissingDataError, match="mosaic.*keep_genotypes='all'"):
        profiles.simulation("ukb_like@4").cohort(
            500, population_seed=1, sampling_seed=2, storage="dense",
            genome=GenomeMap.human_like(300))
