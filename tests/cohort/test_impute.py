"""cohort.impute: parental-genotype imputation and its error metrics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import impute_parental, matrix_error


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=100), psg.Noise(var=0.5))
    p = psg.Population(genome=psg.GenomeMap.uniform(500, n_chrom=2, morgans=2.0),
                       founders=psg.founders.Independent(n=800), traits=arch,
                       mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=11)
    return p.run(2)


def _true_gpar(c):
    store = c.pop.genome
    mo, fa = c.attr("mother"), c.attr("father")
    return (store.genotypes(mo).astype(float) + store.genotypes(fa)).astype(float)


def test_freq_method_is_own_genotype_plus_twice_frequency(pop):
    c = pop.cohort()
    r = impute_parental(c, "freq")
    x = c.genotypes.dosages().astype(float)
    np.testing.assert_allclose(r.g_par, x + 2 * c.genotypes.freq)
    assert r.g_par.shape == (c.n, pop.map.n_sites) and r.method == "freq"
    np.testing.assert_array_equal(r.individuals, c.idx)
    # every member has parents with genotypes: scored against them, exactly as matrix_error
    assert r.n_evaluated == c.n
    assert r.error == matrix_error(_true_gpar(c), r.g_par)
    # E[(g_par - x - 2p)^2] = 2p(1-p) per site under random mating (the untransmitted alleles)
    p = c.genotypes.freq
    assert r.error["mse"] == pytest.approx(np.mean(2 * p * (1 - p)), rel=0.05)
    assert abs(r.error["bias"]) < 0.02
    json.dumps(r.to_dict())
    assert "Parental imputation (freq)" in str(r)


def test_sibs_method_is_twice_the_sibship_mean(pop):
    c = pop.cohort()
    with pytest.warns(UserWarning, match="no full sibling"):
        r = c.impute_parental("sibs")
    x = c.genotypes.dosages().astype(float)
    fam = c.family("sibship")
    for f in np.unique(fam)[:20]:
        rows = np.flatnonzero(fam == f)
        np.testing.assert_allclose(r.g_par[rows], np.broadcast_to(2 * x[rows].mean(0), (rows.size, x.shape[1])))
    sizes = np.bincount(fam)[fam]
    single = sizes == 1
    assert r.diagnostics["n_singletons"] == int(single.sum()) > 0
    np.testing.assert_allclose(r.g_par[single], 2 * x[single])
    assert r.diagnostics["n_sibships"] == np.unique(fam).size
    # with sibs, sibship means beat x + 2p on the rows that have a sibling
    true = _true_gpar(c)
    sib_rows = ~single
    freq = impute_parental(c, "freq", evaluate=False)
    assert freq.error is None
    e_sib = np.mean((r.g_par[sib_rows] - true[sib_rows]) ** 2)
    e_freq = np.mean((freq.g_par[sib_rows] - true[sib_rows]) ** 2)
    assert e_sib < e_freq


def test_pcs_method(pop):
    c = pop.cohort()
    r = impute_parental(c, "pcs", n_pcs=3, sites=np.arange(0, 500, 2))
    assert r.g_par.shape == (c.n, 250) and r.diagnostics["n_pcs"] == 3
    assert 0 < r.diagnostics["pc_reconstruction_r2"] < 1
    assert r.g_par.min() >= 0 and r.g_par.max() <= 4
    x = c.view(np.arange(0, 500, 2)).dosages().astype(float)
    p_i = (r.g_par - x) / 2
    assert p_i.min() >= 0 and p_i.max() <= 1
    unclipped = impute_parental(c, "pcs", n_pcs=3, sites=np.arange(0, 500, 2), clip=False)
    assert unclipped.diagnostics["fraction_af_clipped"] == r.diagnostics["fraction_af_clipped"]
    with pytest.raises(ValueError, match="n_pcs"):
        impute_parental(c, "pcs", n_pcs=0)


def test_callable_method_and_validation(pop):
    c = pop.cohort().sample(100)
    seen = {}

    def oracle(cohort, sites):
        seen["sites"] = sites
        return {"g_par": _true_gpar(cohort)[:, sites], "diagnostics": {"kind": "oracle"}}

    r = c.impute_parental(oracle, sites=np.arange(10, 60))
    np.testing.assert_array_equal(seen["sites"], np.arange(10, 60))
    assert r.method == "oracle" and r.diagnostics == {"kind": "oracle"}
    assert r.error["rmse"] == 0.0 and r.error["corr"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="shape"):
        impute_parental(c, lambda co, s: np.zeros((3, 3)))
    with pytest.raises(ValueError, match="method"):
        impute_parental(c, "nope")


def test_founders_are_not_scored(pop):
    c = pop.cohort(generation=0).sample(50)
    r = impute_parental(c, "freq")
    assert r.error is None and r.n_evaluated == 0


def test_matrix_error_by_hand():
    t = np.array([[0.0, 1, 2], [2, 1, 0]])
    m = np.array([[0.0, 1, 1], [2, 2, 0]])
    e = matrix_error(t, m)
    assert e["mse"] == pytest.approx(2 / 6) and e["rmse"] == pytest.approx(math.sqrt(2 / 6))
    assert e["mae"] == pytest.approx(2 / 6) and e["bias"] == pytest.approx(0.0)
    assert e["corr"] == pytest.approx(np.corrcoef(t.ravel(), m.ravel())[0, 1])
    rows = [np.corrcoef(t[i], m[i])[0, 1] for i in range(2)]
    assert e["mean_row_corr"] == pytest.approx(np.mean(rows))
    # column 1 of t is constant: its correlation is undefined and skipped
    assert e["n_defined_col_corr"] == 2
    with pytest.raises(ValueError, match="shape"):
        matrix_error(t, m[:, :2])
