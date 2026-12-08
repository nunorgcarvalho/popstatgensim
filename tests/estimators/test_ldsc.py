"""LD Scores and LD Score regression through Falconer, plus the native LD Score reference."""

import json
import sys

import numpy as np
import pytest

from helpers import estimator_sims as S

from popstatgensim import estimators as est
from popstatgensim.cohort import LDScores, intersect
from popstatgensim.core.errors import OptionalDependencyError
from popstatgensim.estimators import ld_scores

Z = 5.0
M_SITES, N_GWAS, N_REF = 6000, 3000, 1000


def _map(m, n_chrom=2, spacing_cm=0.01):
    per = m // n_chrom
    return np.repeat(np.arange(1, n_chrom + 1), per), np.tile(np.arange(per) * spacing_cm, n_chrom)


def _packed(D):
    """PLINK .bed SNP-major 2-bit layout, allele counted by D as A1 (2 copies -> 00, 1 -> 10,
    0 -> 11), four individuals per byte, the first in the low bits."""
    n, m = D.shape
    codes = np.choose(np.asarray(D, dtype=np.int64), [3, 2, 0]).T          # (m, n)
    pad = (-n) % 4
    codes = np.concatenate([codes, np.zeros((m, pad), dtype=np.int64)], axis=1).reshape(m, -1, 4)
    return (codes[..., 0] | codes[..., 1] << 2 | codes[..., 2] << 4 | codes[..., 3] << 6).astype(np.uint8)


class _Map:
    def __init__(self, chrom, pos_cm):
        self.chrom, self.pos_cm = chrom, pos_cm


class _View:
    """Stand-in for a GenotypeView."""

    def __init__(self, D, chrom, pos_cm, sites):
        self.D, self.n, self.m, self.sites = D, D.shape[0], D.shape[1], sites
        self.map = _Map(chrom, pos_cm)

    def dosages(self, sites=None):
        return self.D.astype(np.uint8)

    def packed_bed(self):
        return _packed(self.D)


@pytest.fixture(scope="module")
def panel():
    """Genotypes with LD that varies along two chromosomes; GWAS and reference individuals."""
    rng = np.random.default_rng(41)
    G, _ = S.genotypes(rng, N_GWAS + N_REF, M_SITES, block=M_SITES // 2, rho=S.varying_rho(M_SITES))
    chrom, cm = _map(M_SITES)
    gwas, ref = G[:N_GWAS], G[N_GWAS:]
    return dict(rng=rng, gwas=gwas, ref=ref, X=S.standardize(gwas), chrom=chrom, cm=cm)


@pytest.fixture(scope="module")
def ld(panel):
    pytest.importorskip("falconer")
    return ld_scores(panel["ref"], map=(panel["chrom"], panel["cm"]))


def _ss(panel, y):
    return S.sumstats(panel["gwas"], y, chrom=panel["chrom"])


def _within(r, name, truth):
    e, s = r.params[name]
    assert abs(e - truth) < Z * s, (name, e, s, truth)


# ---- LD Scores ----
def test_native_ld_scores_small_case_by_hand():
    rng = np.random.default_rng(0)
    D = rng.binomial(2, 0.3, (40, 5))
    D[:, 3] = 0                                                       # monomorphic: dropped
    chrom = np.array([1, 1, 1, 2, 2])
    cm = np.array([0.0, 0.5, 2.0, 0.0, 0.1])
    L = ld_scores(D, map=(chrom, cm), window_cm=1.0, backend="native", sites=[2, 4, 6, 8, 10])
    assert L.site.tolist() == [2, 4, 6, 10] and L.n_ref == 40 and L.m_total == 4.0
    r = np.corrcoef(D[:, [0, 1]], rowvar=False)[0, 1]
    r2 = r * r - (1 - r * r) / 38
    assert L.l2[0] == pytest.approx(1 + r2) and L.l2[1] == pytest.approx(1 + r2)
    assert L.l2[2] == pytest.approx(1.0) and L.l2[3] == pytest.approx(1.0)  # alone in its window


def test_native_and_falconer_agree(panel):
    pytest.importorskip("falconer")
    rng = np.random.default_rng(1)
    ref = panel["ref"][:, :1200].copy()
    ref[:, 7] = 2                                                      # monomorphic site
    chrom, cm = _map(1200)
    annot = np.column_stack([rng.random(1200) < 0.3, rng.uniform(0, 1, 1200)])
    for kw in ({}, {"annot": annot, "annot_names": ["bin", "cont"]}):
        a = ld_scores(ref, map=(chrom, cm), window_cm=0.5, **kw)
        b = ld_scores(ref, map=(chrom, cm), window_cm=0.5, backend="native", **kw)
        assert a.m == b.m == 1199 and np.array_equal(a.site, b.site) and 7 not in a.site
        assert np.allclose(a.l2, b.l2, rtol=1e-9, atol=1e-9)
        assert np.allclose(a.m_total, b.m_total) and np.allclose(a.m_common, b.m_common)
    assert a.annot_names == ["bin", "cont"]
    # a genotype view: Falconer reads its packed .bed, native its dosages
    view = _View(ref, chrom, cm, np.arange(100, 1300))
    v = ld_scores(view, window_cm=0.5)
    assert np.array_equal(v.site, np.delete(np.arange(100, 1300), 7))
    assert np.allclose(v.l2, ld_scores(ref, map=(chrom, cm), window_cm=0.5).l2, rtol=1e-9, atol=1e-9)
    assert np.allclose(ld_scores(view, window_cm=0.5, backend="native").l2, v.l2, rtol=1e-9, atol=1e-9)


def test_ld_scores_validation_and_optional_falconer(monkeypatch):
    D = np.random.default_rng(0).binomial(2, 0.4, (30, 6))
    with pytest.raises(ValueError, match="map"):
        ld_scores(D)
    with pytest.raises(ValueError, match="contiguous"):
        ld_scores(D, map=(np.array([1, 2, 1, 2, 1, 2]), np.zeros(6)), backend="native")
    with pytest.raises(ValueError, match="decrease"):
        ld_scores(D, map=(np.ones(6), np.array([0, 1, 0.5, 2, 3, 4.0])), backend="native")
    monkeypatch.setitem(sys.modules, "falconer", None)
    assert ld_scores(D, map=(np.ones(6), np.arange(6.0)), backend="native").m == 6
    with pytest.raises(OptionalDependencyError):
        ld_scores(D, map=(np.ones(6), np.arange(6.0)))


# ---- h2 ----
def test_h2_constrained_recovers_truth_free_reports_intercept(panel, ld):
    y = S.phenotype(panel["rng"], [panel["X"]], [0.4], 0.6)
    ss = _ss(panel, y)
    con = est.ldsc_h2(ss, ld, intercept=1.0, truth={"h2": 0.4})
    assert con.method == "ldsc_h2"
    _within(con, "h2", 0.4)
    assert con.params["intercept"][0] == 1.0 and np.isnan(con.params["intercept"][1])
    assert "ratio" not in con.params and con.diagnostics["intercept_constrained"]
    assert con.diagnostics["m_convention"] == "all" and con.diagnostics["M"] == [float(ld.m_total)]
    assert con.compare()[0][0] == "h2"
    free = est.ldsc_h2(ss, ld)
    assert {"h2", "intercept", "ratio", "mean_chisq", "lambda_gc"} <= set(free.params)
    _within(free, "intercept", 1.0)
    _within(free, "h2", 0.4)
    assert np.isfinite(free.params["intercept"][1]) and not free.diagnostics["intercept_constrained"]
    assert free.params["h2"][1] > con.params["h2"][1]
    # Falconer's real-data "fewer than 200k SNPs" warning is off unless asked for
    assert not any("200k" in m for m in con.messages + free.messages)
    assert any("200k" in m for m in est.ldsc_h2(ss, ld, intercept=1.0, warn_small=True).messages)
    common = est.ldsc_h2(ss, ld, intercept=1.0, m="common")
    assert common.params["h2"][0] == pytest.approx(con.params["h2"][0] * ld.m_common / ld.m_total)
    json.dumps(con.to_dict())
    json.dumps(free.to_dict())


def test_free_intercept_needs_ld_variation(panel, ld):
    """The documented caveat: with nearly uniform LD the free intercept is not identified."""
    pytest.importorskip("falconer")
    rng = np.random.default_rng(43)
    G, _ = S.genotypes(rng, N_GWAS + N_REF, M_SITES)                 # independent sites
    chrom, cm = _map(M_SITES)
    Lu = ld_scores(G[N_GWAS:], map=(chrom, cm))
    assert Lu.l2.std() < 0.1 * ld.l2.std()
    yu = S.phenotype(rng, [S.standardize(G[:N_GWAS])], [0.4], 0.6)
    ssu = S.sumstats(G[:N_GWAS], yu, chrom=chrom)
    ratio_uniform = est.ldsc_h2(ssu, Lu).params["h2"][1] / est.ldsc_h2(ssu, Lu, intercept=1.0).params["h2"][1]
    y = S.phenotype(panel["rng"], [panel["X"]], [0.4], 0.6)
    ss = _ss(panel, y)
    ratio_varying = est.ldsc_h2(ss, ld).params["h2"][1] / est.ldsc_h2(ss, ld, intercept=1.0).params["h2"][1]
    assert ratio_uniform > 10 and ratio_varying < 5
    _within(est.ldsc_h2(ssu, Lu, intercept=1.0), "h2", 0.4)          # constrained still works


def test_partitioned_h2_two_annotations(panel):
    pytest.importorskip("falconer")
    rng = np.random.default_rng(44)
    hi = rng.random(M_SITES) < 0.5
    annot = np.column_stack([hi, ~hi]).astype(float)
    La = ld_scores(panel["ref"], map=(panel["chrom"], panel["cm"]), annot=annot, annot_names=["hi", "lo"])
    X = panel["X"]
    y = S.phenotype(rng, [X[:, hi], X[:, ~hi]], [0.3, 0.1], 0.6)
    r = est.ldsc_h2(_ss(panel, y), La, intercept=1.0, truth={"h2[hi]": 0.3, "h2[lo]": 0.1})
    for name in ("h2[hi]", "h2[lo]", "prop[hi]", "enrichment[hi]", "coef[lo]"):
        assert name in r.params
    _within(r, "h2[hi]", 0.3)
    _within(r, "h2[lo]", 0.1)
    _within(r, "h2", 0.4)
    assert any("row sums" in m for m in r.messages)
    # explicit unpartitioned weights give the same fit (the annotations partition the sites)
    w = ld_scores(panel["ref"], map=(panel["chrom"], panel["cm"]))
    r2 = est.ldsc_h2(_ss(panel, y), La, weights=w, intercept=1.0)
    assert r2.params["h2[hi]"][0] == pytest.approx(r.params["h2[hi]"][0], rel=1e-6)
    e = r.get("enrichment", "hi")
    assert (e.name, e.param, e.label) == ("enrichment[hi]", "enrichment", "hi")
    # any annotation name is a legal label, even one that spells another quantity
    La.annot_names = ["liab", "a.b c"]
    r3 = est.ldsc_h2(_ss(panel, y), La, intercept=1.0)
    assert r3.get("h2", "liab").estimate == pytest.approx(r.params["h2[hi]"][0])
    assert {"h2[liab]", "h2[a.b c]", "prop[a.b c]"} <= set(r3.params) and "h2_liab" not in r3.params


def test_mismatched_sites_are_intersected(panel, ld):
    y = S.phenotype(panel["rng"], [panel["X"]], [0.4], 0.6)
    ss = _ss(panel, y)
    ss_sub = ss.subset(ss.site[ss.site % 3 != 0])
    ld_sub = ld.subset(ld.site[500:])
    r = est.ldsc_h2(ss_sub, ld_sub, intercept=1.0)
    a, b = intersect(ss_sub, ld_sub)
    ref = est.ldsc_h2(a, b, intercept=1.0)
    assert set(r.params) == set(ref.params)
    for k, v in ref.params.items():          # equal to rounding at more than one thread
        assert r.params[k] == pytest.approx(v, rel=1e-12, nan_ok=True), k
    assert r.diagnostics["n_snp"] == a.m == len(np.intersect1d(ss_sub.site, ld_sub.site))
    assert any("common" in m for m in r.messages)
    disjoint = LDScores(site=ld.site + 10**6, l2=ld.l2, m_total=ld.m_total, m_common=ld.m_common,
                        window_cm=1.0, n_ref=ld.n_ref)
    with pytest.raises(ValueError, match="no site in common"):
        est.ldsc_h2(ss, disjoint)


# ---- rg ----
def test_rg_recovers_genetic_correlation(panel, ld):
    rng = np.random.default_rng(45)
    X = panel["X"]
    m = X.shape[1]
    b1 = rng.normal(0, np.sqrt(0.4 / m), m)
    b2 = 0.6 * b1 + 0.8 * rng.normal(0, np.sqrt(0.4 / m), m)          # rg = 0.6
    y1 = X @ b1 + rng.normal(0, np.sqrt(0.6), len(X))
    y2 = X @ b2 + rng.normal(0, np.sqrt(0.6), len(X))
    s1, s2 = _ss(panel, y1), _ss(panel, y2)
    # same individuals in both GWAS: the gencov intercept is their phenotypic correlation
    rho_p = float(np.corrcoef(y1, y2)[0, 1])
    r = est.ldsc_rg(s1, s2, ld, intercepts=(1.0, 1.0, rho_p), truth={"rg": 0.6, "h2_1": 0.4, "h2_2": 0.4})
    assert r.method == "ldsc_rg"
    assert {"rg", "gencov", "gencov_intercept", "h2_1", "h2_2", "h2_1_intercept", "h2_2_intercept"} <= set(r.params)
    _within(r, "rg", 0.6)
    _within(r, "h2_1", 0.4)
    _within(r, "h2_2", 0.4)
    assert r.diagnostics["out_of_bounds"] is False and r.diagnostics["intercepts"] == [1.0, 1.0, rho_p]
    assert [row[0] for row in r.compare()] == ["rg", "h2_1", "h2_2"]
    json.dumps(r.to_dict())
    free = est.ldsc_rg(s1, s2, ld)
    assert np.isfinite(free.params["gencov_intercept"][1])
    s2_flipped = S.sumstats(panel["gwas"], y2, chrom=panel["chrom"])
    s2_flipped.a1, s2_flipped.a2 = "C", "A"
    with pytest.raises(ValueError, match="different alleles"):
        est.ldsc_rg(s1, s2_flipped, ld)


def test_registry_entries():
    assert {"ld_scores", "ldsc_h2", "ldsc_rg"} <= set(est.available())
    assert est.get("ldsc_h2").requires == {"sumstats": "sumstats", "ld": "ld_scores"}
    assert est.get("ldsc_rg").requires == {"sumstats_1": "sumstats", "sumstats_2": "sumstats", "ld": "ld_scores"}
    assert est.get("ld_scores").requires == {"genotypes": "genotypes"}
    assert est.get("ld_scores").dependencies == ()
