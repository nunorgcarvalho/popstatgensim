"""cohort.grm.dgrm against a dense numpy reference of the alpha's two constructions."""

from __future__ import annotations

import numpy as np
import pytest

from helpers.populations import simple_arch, small_population

from popstatgensim.cohort import dgrm, grm


@pytest.fixture(scope="module")
def cohort():
    pop = small_population(n=150, sites=300, n_chrom=3, demes=1, traits=simple_arch(n_causal=50),
                           generations=1, seed=4)
    return pop.cohort()


def _Z(view):
    x = view.dosages().astype(float)
    p = x.mean(0) / 2
    keep = (p > 0) & (p < 1)
    return (x[:, keep] - 2 * p[keep]) / np.sqrt(2 * p[keep] * (1 - p[keep])), keep


def test_genome_wide_matches_reference(cohort):
    Z, _ = _Z(cohort.genotypes)
    n, M = Z.shape
    K = Z @ Z.T / M
    H = K @ K - (n / M) * K
    D = H / (np.trace(H) / n)
    out = dgrm(cohort)
    np.testing.assert_allclose(out.K, D, atol=2e-6)  # float32 site blocks
    assert out.n_sites == M and out.label == "dgrm"
    np.testing.assert_array_equal(out.individuals, cohort.idx)
    assert np.mean(np.diag(out.K)) == pytest.approx(1.0)
    np.testing.assert_array_equal(out.K, out.K.T)
    again = cohort.dgrm(grm=grm(cohort))
    np.testing.assert_allclose(again.K, D, atol=2e-6)


def test_between_chroms_matches_reference(cohort):
    view = cohort.genotypes
    x = view.dosages().astype(float)
    p = x.mean(0) / 2
    chrom = cohort.pop.map.chrom
    keep = (p > 0) & (p < 1)
    n = x.shape[0]
    S = np.zeros((n, n))
    W = np.zeros((n, n))
    m_c = []
    for c in np.unique(chrom):
        cols = keep & (chrom == c)
        Zc = (x[:, cols] - 2 * p[cols]) / np.sqrt(2 * p[cols] * (1 - p[cols]))
        Sc = Zc @ Zc.T
        S += Sc
        W += Sc @ Sc
        m_c.append(cols.sum())
    M = sum(m_c)
    B = (S @ S - W) / (n * M ** 2)
    pi = np.array(m_c) / M
    D = (1 - np.sum(pi ** 2)) / (np.trace(B) / n) * B
    out = cohort.dgrm("between_chroms")
    np.testing.assert_allclose(out.K, D, atol=2e-6)  # float32 site blocks
    assert out.n_sites == M
    assert np.mean(np.diag(out.K)) == pytest.approx(1 - np.sum(pi ** 2))


def test_errors(cohort):
    with pytest.raises(ValueError, match="method"):
        dgrm(cohort, method="dominance")
    one = cohort.view(np.flatnonzero(cohort.pop.map.chrom == 0))
    with pytest.raises(ValueError, match="two chromosomes"):
        dgrm(one, method="between_chroms")
    with pytest.raises(ValueError, match="genome_wide"):
        dgrm(cohort, method="between_chroms", grm=grm(cohort))
    with pytest.raises(ValueError, match="individuals"):
        dgrm(cohort.subset(np.arange(10)), grm=grm(cohort))
