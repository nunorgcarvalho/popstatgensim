"""PRS-CS through Falconer, and PolygenicScore."""

import json
import math

import numpy as np
import pytest

from helpers import estimator_sims as S

from popstatgensim.cohort import LDBlocks, intersect
from popstatgensim.estimators import PolygenicScore

MCMC = dict(n_iter=300, n_burnin=150)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(31)
    m = 240
    G, p = S.genotypes(rng, 3600, m, block=20, rho=0.9)
    X = S.standardize(G, p)
    beta = rng.normal(0, np.sqrt(0.5 / m), m)
    gv = X @ beta
    y = gv + rng.normal(0, np.sqrt(0.5), len(gv))
    train, ref, test = slice(0, 2000), slice(2000, 2600), slice(2600, 3600)
    ss = S.sumstats(G[train], y[train], chrom=np.repeat([1, 2], m // 2))
    ld = S.ld_blocks(G[ref], 20)
    return dict(G=G, y=y, gv=gv, ss=ss, ld=ld, test=test)


class _View:
    """Stand-in for a GenotypeView: dosages(sites) at global site indices."""

    def __init__(self, G):
        self.G = G
        self.asked = None

    def dosages(self, sites):
        self.asked = np.asarray(sites)
        return self.G[:, self.asked].astype(np.uint8)


class _Cohort:
    def __init__(self, view):
        self.genotypes = view


def test_weights_equal_a_direct_falconer_call(data):
    fp = pytest.importorskip("falconer.prscs")
    from popstatgensim.estimators import prscs

    ss, ld = data["ss"], data["ld"]
    pgs = prscs(ss, ld, seed=7, **MCMC)
    bm = ss.beta / ss.se / np.sqrt(ss.n)                        # Falconer's standardized marginal
    with fp.ld_from_blocks([r for _, r in ld.blocks]) as obj:
        ref = fp.fit(obj, bm, float(ss.n[0]), seed=7, maf=ld.freq, **MCMC)
    assert np.array_equal(pgs.weights, ref.beta_per_allele)
    assert np.allclose(pgs.weights, ref.beta_std / np.sqrt(2 * ld.freq * (1 - ld.freq)))
    assert pgs.site.tolist() == ss.site.tolist() and pgs.method == "prscs"
    r = pgs.result
    assert set(r.params) == {"phi", "sigma"} and math.isnan(r.params["phi"][1])
    assert r.raw is not None and r.versions["falconer"]
    assert pgs.info["n_gwas"] == 2000 and pgs.info["seed"] == 7
    json.dumps(r.to_dict())


def test_predicts_out_of_sample_and_score_input_kinds(data):
    pytest.importorskip("falconer")
    from popstatgensim.estimators import prscs

    pgs = prscs(data["ss"], data["ld"], seed=1, **MCMC)
    Gt = data["G"][data["test"]]
    s_arr = pgs.score(Gt)
    view = _View(Gt)
    s_view = pgs.score(view)
    assert np.allclose(s_arr, s_view) and view.asked.tolist() == pgs.site.tolist()
    assert np.allclose(pgs.score(_Cohort(_View(Gt))), s_arr)
    ev = pgs.evaluate(data["y"][data["test"]], data["gv"][data["test"]], genotypes=Gt)
    assert ev.method == "pgs_eval"
    r2p, r2g = ev.params["r2_phenotype"][0], ev.params["r2_genetic"][0]
    # expected r2 with the phenotype ~ 0.4 here; marginal weights give ~ 0.3
    assert r2p > 0.2 and r2g > r2p
    assert np.isfinite(ev.params["r2_phenotype"][1]) and ev.params["r2_phenotype"][1] > 0
    with pytest.raises(ValueError, match="aligned"):
        pgs.score(Gt[:, :-1])


def test_intersection_and_dropped_sites(data):
    pytest.importorskip("falconer")
    from popstatgensim.estimators import prscs

    ss, ld = data["ss"], data["ld"]
    ld_sub = ld.subset(ld.site[10:])                     # reference lacks the first 10 sites
    freq = ld_sub.freq.copy()
    freq[5] = 0.0                                        # monomorphic in the panel
    ld_mono = LDBlocks(site=ld_sub.site, blocks=ld_sub.blocks, n_ref=ld_sub.n_ref, freq=freq)
    pgs = prscs(ss, ld_mono, seed=1, **MCMC)
    assert pgs.m == ld.m - 11 and ld_sub.site[5] not in pgs.site
    msgs = " ".join(pgs.result.messages)
    assert "sites in both" in msgs and "1 sites dropped" in msgs
    no_freq = LDBlocks(site=ld.site, blocks=ld.blocks, n_ref=ld.n_ref)
    with pytest.raises(ValueError, match="freq"):
        prscs(ss, no_freq, **MCMC)


def test_by_chromosome_and_phi_grid(data):
    pytest.importorskip("falconer")
    from popstatgensim.estimators import prscs

    ss, ld = data["ss"], data["ld"]
    pc = prscs(ss, ld, seed=1, by_chromosome=True, truth={"phi[chr1]": 0.01}, **MCMC)
    assert set(pc.result.params) == {"phi[chr1]", "sigma[chr1]", "phi[chr2]", "sigma[chr2]"}
    assert pc.result.compare()[0][0] == "phi[chr1]"
    e = pc.result.get("sigma", "chr2")
    assert (e.param, e.label, e.traits) == ("sigma", "chr2", ())
    assert e.estimate == pc.result.params["sigma[chr2]"][0]
    grid = prscs(ss, ld, seed=1, phi=[1e-2, 1e-4], **MCMC)
    assert isinstance(grid, list) and len(grid) == 2
    assert set(grid[0].result.params) == {"phi", "sigma"}
    assert grid[0].result.params["phi"][0] == pytest.approx(1e-2)
    # a grid by chromosome: each score has one phi/sigma pair per chromosome, its own value's
    gc = prscs(ss, ld, seed=1, phi=[1e-2, 1e-4], by_chromosome=True, **MCMC)
    assert set(gc[1].result.params) == set(pc.result.params)
    assert gc[1].result.get("phi", "chr2").estimate == pytest.approx(1e-4)
    raw = gc[1].result.raw
    want = {e.name.replace(",phi=0.0001", ""): e.estimate for e in raw.table() if "phi=0.0001" in e.name}
    assert want == {k: v[0] for k, v in gc[1].result.params.items()}
    assert grid[1].info["phi"] == pytest.approx(1e-4)
    single = prscs(ss, ld, seed=1, phi=1e-4, **MCMC)
    assert np.allclose(single.weights, grid[1].weights)
    assert np.abs(grid[1].weights).sum() < np.abs(grid[0].weights).sum()   # stronger shrinkage
    rng = np.random.default_rng(0)
    assert prscs(ss, ld, seed=rng, **MCMC).info["seed"] is not None


def test_polygenic_score_evaluate_exact():
    rng = np.random.default_rng(2)
    n = 400
    s, g = rng.standard_normal(n), rng.standard_normal(n)
    y = 0.5 * s + rng.standard_normal(n)
    y[:3] = np.nan
    pgs = PolygenicScore([1, 5], [0.1, -0.2])
    ev = pgs.evaluate(y, g, scores=s, truth={"r2_phenotype": 0.2})
    ok = np.isfinite(y)
    r = np.corrcoef(s[ok], y[ok])[0, 1]
    assert ev.params["r2_phenotype"][0] == pytest.approx(r * r)
    assert ev.params["r2_phenotype"][1] == pytest.approx(2 * abs(r) * (1 - r * r) / np.sqrt(ok.sum()))
    assert ev.diagnostics["n_r2_phenotype"] == n - 3 and ev.diagnostics["n_r2_genetic"] == n
    assert ev.compare()[0][3] == 0.2
    with pytest.raises(ValueError, match="genotypes or scores"):
        pgs.evaluate(y)


def test_polygenic_score_subset_and_intersect():
    pgs = PolygenicScore([1, 5, 9], [0.1, -0.2, 0.3], info={"phi": None})
    sub = pgs.subset([9, 1])
    assert sub.site.tolist() == [1, 9] and sub.weights.tolist() == [0.1, 0.3]
    ss = S.sumstats(np.random.default_rng(0).binomial(2, 0.3, (50, 6)), np.arange(50.0), site=[0, 1, 2, 5, 7, 9])
    a, b = intersect(pgs, ss)
    assert a.site.tolist() == b.site.tolist() == [1, 5, 9]
    D = np.array([[0, 1, 2], [2, 2, 0]], dtype=np.uint8)
    assert pgs.score(D).tolist() == pytest.approx([0.4, -0.2])
    with pytest.raises(ValueError, match="increasing"):
        PolygenicScore([3, 1], [0.0, 0.0])


def test_score_on_a_site_subset_view_uses_global_sites():
    """Audit batch 5, #2: a GenotypeView's dosages take view positions; the score's global
    sites are mapped into the view (they decoded the wrong sites on a site-subset view)."""
    import popstatgensim as psg
    from popstatgensim.cohort.genotypes import GenotypeView

    pop = psg.Population(genome=psg.GenomeMap.uniform(60), founders=psg.founders.Independent(n=30),
                         traits=None, seed=4).run(1)
    store = pop.genome
    ids = np.arange(pop.individuals.n)
    full = GenotypeView(store, ids)
    view = GenotypeView(store, ids, np.arange(10, 50))
    pgs = PolygenicScore(np.array([10, 15, 20]), np.array([1.0, -2.0, 0.5]))
    want = full.dosages(np.array([10, 15, 20])) @ pgs.weights
    np.testing.assert_allclose(pgs.score(view), want)
    with pytest.raises(ValueError, match="not in the genotype view"):
        PolygenicScore(np.array([5, 15]), np.array([1.0, 1.0])).score(view)
