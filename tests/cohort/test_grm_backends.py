"""Falconer and native backends of dgrm, rdr_grms and grm_partition agree (single precision)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, simple_arch, small_population

from popstatgensim.cohort import dgrm, grm, grm_partition, rdr_grms
from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.core import OptionalDependencyError

pytestmark = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")

TOL = 2e-6


@pytest.fixture(scope="module")
def pop():
    return small_population(n=120, sites=400, n_chrom=4, demes=2, traits=simple_arch(n_causal=50),
                            generations=2, seed=9)


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort()


@pytest.mark.parametrize("method", ["genome_wide", "between_chroms"])
def test_dgrm_backends_agree(cohort, method):
    a = dgrm(cohort, method=method)
    b = dgrm(cohort, method=method, backend="native")
    np.testing.assert_allclose(a.K, b.K, atol=TOL)
    assert a.n_sites == b.n_sites and a.label == b.label == "dgrm"
    np.testing.assert_array_equal(a.individuals, cohort.idx)
    np.testing.assert_array_equal(a.K, a.K.T)
    assert dgrm(cohort, method=method, dtype=np.float32).K.dtype == np.float32


def test_dgrm_default_method_is_genome_wide_on_both_backends(cohort):
    """Falconer's own default is 'between_chroms'; psgs's stays 'genome_wide' and is explicit."""
    np.testing.assert_allclose(dgrm(cohort).K, dgrm(cohort, method="genome_wide").K, atol=0)
    assert not np.allclose(dgrm(cohort).K, dgrm(cohort, method="between_chroms").K, atol=1e-3)


def test_dgrm_given_grm_is_used_natively(cohort):
    K = grm(cohort, backend="native")
    a = cohort.dgrm(grm=K)                              # default backend: the given GRM is used
    np.testing.assert_allclose(a.K, dgrm(cohort, backend="native").K, atol=1e-12)
    b = cohort.dgrm(grm=grm(cohort))                    # a Falconer GRM: single precision
    np.testing.assert_allclose(b.K, a.K, atol=TOL)


def test_dgrm_many_chromosomes(pop):
    """One site per chromosome (independent sites): Falconer's construction still agrees."""
    c = pop.cohort()
    v = c.view(np.arange(0, pop.genome.n_sites, 4)[:60])
    n_chrom = np.unique(v.store.map.chrom[v.sites]).size
    assert n_chrom >= 2
    np.testing.assert_allclose(dgrm(v, method="between_chroms").K,
                               dgrm(v, method="between_chroms", backend="native").K, atol=TOL)


def test_dgrm_error_parity(cohort):
    one = cohort.view(np.flatnonzero(cohort.pop.map.chrom == 0))
    for backend in ("falconer", "native"):
        with pytest.raises(ValueError, match="method"):
            dgrm(cohort, method="dominance", backend=backend)
        with pytest.raises(ValueError, match="two chromosomes"):
            dgrm(one, method="between_chroms", backend=backend)
        with pytest.raises(ValueError, match="genome_wide"):
            dgrm(cohort, method="between_chroms", grm=grm(cohort), backend=backend)
        with pytest.raises(ValueError, match="individuals"):
            dgrm(cohort.subset(np.arange(10)), grm=grm(cohort), backend=backend)


def test_rdr_backends_agree_including_parents_in_the_sample(pop):
    """Offspring of generation 2 with generation 1 in the sample too: a parent can be both."""
    for c in (pop.cohort(), pop.cohort(generations=[-2, -1])):
        kept, a = c.rdr_grms()
        kept2, b = c.rdr_grms(backend="native")
        assert kept.n == kept2.n
        for x, y in zip(a, b):
            np.testing.assert_allclose(x.K, y.K, atol=TOL)
            assert x.n_sites == y.n_sites and x.label == y.label
            np.testing.assert_array_equal(x.individuals, kept.idx)
        assert [g.label for g in a] == ["o", "p", "op"]


def test_rdr_labels_and_store_check(pop, cohort):
    kept, par_mo, par_fa = cohort.with_parents()
    store = pop.genome
    out = rdr_grms(kept.genotypes, GenotypeView(store, par_mo), GenotypeView(store, par_fa),
                   labels=("a", "b", "c"), block_size=17, dtype=np.float32)
    assert [g.label for g in out] == ["a", "b", "c"] and out[0].K.dtype == np.float32


def test_partition_backends_agree(cohort):
    for spec in ("maf3", "ld_tertiles", np.where(np.arange(cohort.pop.genome.n_sites) % 3 == 0, "a", "b")):
        for alpha in (-1.0, 0.0):
            a = grm_partition(cohort, spec, alpha=alpha, rest="rest" if isinstance(spec, np.ndarray) else None)
            b = grm_partition(cohort, spec, alpha=alpha, backend="native",
                              rest="rest" if isinstance(spec, np.ndarray) else None)
            assert a.labels == b.labels
            np.testing.assert_array_equal(a.counts, b.counts)
            np.testing.assert_allclose(a.denominators, b.denominators)
            np.testing.assert_array_equal(a.codes, b.codes)
            for x, y in zip(a, b):      # a class of three sites has entries of order 100
                np.testing.assert_allclose(x.K, y.K, atol=TOL * max(1.0, np.abs(y.K).max()))
                assert x.n_sites == y.n_sites


def test_missing_falconer_and_auto(cohort, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "falconer", None)
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        dgrm(cohort, method="between_chroms")
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        cohort.rdr_grms()
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        cohort.grm_partition("maf3")
    assert cohort.dgrm("between_chroms", backend="auto").K.shape == (cohort.n, cohort.n)
    assert len(cohort.rdr_grms(backend="auto")[1]) == 3
    assert len(cohort.grm_partition("maf3", backend="auto")) == 3
    for fn in (dgrm,):
        with pytest.raises(ValueError, match="backend"):
            fn(cohort, backend="plink")
