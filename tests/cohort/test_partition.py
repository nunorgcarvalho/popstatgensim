"""SNP-partitioned GRMs: streaming, partition specs, sum rule, enrichment recovery."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available

import popstatgensim as psg
from popstatgensim.cohort import GRMPartition, grm, grm_partition
from popstatgensim.cohort.partition import PARTITION_PRESETS
from popstatgensim.estimators import greml
from popstatgensim.estimators._cohort import cohort_truth

M = 3000
ANN = np.zeros(M, dtype=bool)
ANN[::5] = True


@pytest.fixture(scope="module")
def cohort():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, sites=ANN, name="enr"), psg.Additive(var=0.1, name="bg"),
               psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.uniform(M, n_chrom=3, morgans=3.0),
                         founders=psg.founders.Independent(n=600), traits=arch, seed=3).run(0)
    return pop.cohort()


def test_classes_sum_to_the_single_grm(cohort):
    labels = np.where(ANN, "enr", "rest")
    for alpha in (-1.0, 0.0):
        P = cohort.grm_partition(labels, alpha=alpha)
        assert isinstance(P, GRMPartition) and P.labels == ["enr", "rest"]
        whole = grm(cohort, alpha=alpha)
        poly = int(((cohort.genotypes.freq > 0) & (cohort.genotypes.freq < 1)).sum())
        assert P.counts.sum() == poly == whole.n_sites
        np.testing.assert_allclose(P.combined(), whole.K, atol=1e-5)
        if alpha == -1.0:
            np.testing.assert_array_equal(P.denominators, P.counts)
            np.testing.assert_allclose(sum(c * g.K for c, g in zip(P.counts, P)) / poly, whole.K,
                                       atol=1e-5)
        assert [g.n_sites for g in P] == list(P.counts) and P["enr"] is P[0]
    sub = cohort.grm_partition(labels)["enr"]
    ref = grm(cohort.view(cohort.genotypes.sites[ANN]))
    np.testing.assert_allclose(sub.K, ref.K, atol=1e-5)
    assert sub.n_sites == ref.n_sites


def test_partition_specs_agree(cohort):
    base = cohort.grm_partition(ANN.astype(int))
    # annotation matrix, mapping, label strings, and a rest class for sites in no column
    two = cohort.grm_partition(np.column_stack([ANN, ~ANN]), names=["1", "0"])
    np.testing.assert_allclose(two["1"].K, base["1"].K)
    mp = cohort.grm_partition({"a": ANN, "b": ~ANN})
    np.testing.assert_allclose(mp["a"].K, base["1"].K)
    part_only = cohort.grm_partition(ANN[:, None], names=["a"], rest="other")
    assert part_only.labels == ["a", "other"]
    np.testing.assert_allclose(part_only["other"].K, base["0"].K)
    obj = np.where(ANN, "x", None)
    assert cohort.grm_partition(obj, rest="z").labels == ["x", "z"]
    with pytest.raises(ValueError, match="overlap"):
        cohort.grm_partition(np.column_stack([ANN, ANN]))
    with pytest.raises(ValueError, match="two classes"):
        cohort.grm_partition(np.zeros(M, int))
    with pytest.raises(ValueError, match="one entry per site"):
        cohort.grm_partition(np.zeros(M - 1, int))
    with pytest.raises(ValueError, match="unknown partition preset"):
        cohort.grm_partition("nope")


def test_maf_and_ld_bins(cohort):
    p = np.asarray(cohort.genotypes.freq)
    maf = np.minimum(p, 1 - p)
    P = cohort.grm_partition("maf3")
    assert all(lab.startswith("maf_") for lab in P.labels) and 2 <= len(P) <= 3
    for k, g in enumerate(P):
        assert g.n_sites == int((P.codes == k).sum())
    P2 = cohort.grm_partition(("maf", [0.2]))
    low = (maf > 0) & (maf < 0.2)
    assert P2.counts[0] == low.sum() and P2.counts[1] == (maf >= 0.2).sum()
    assert set(PARTITION_PRESETS) >= {"maf2", "maf5", "ld_median", "ld_quartiles"}
    l2 = np.random.default_rng(1).uniform(size=M)
    Q = cohort.grm_partition("ld_quartiles", ld_scores=l2)
    assert len(Q) == 4 and Q.counts.sum() == int(((p > 0) & (p < 1)).sum())
    assert Q.counts.max() - Q.counts.min() <= 2
    L = cohort.grm_partition("ld_median", ld_window_cm=0.5)        # LD Scores from the view
    assert len(L) == 2 and abs(int(L.counts[0]) - int(L.counts[1])) <= 2


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_enrichment_recovers_the_simulated_enrichment(cohort):
    part_labels = ANN.astype(int)
    res = greml(cohort, "y", components="snp_partition", partition=part_labels)
    assert res.diagnostics["components"] == ["0", "1"]
    T = res.truth
    assert set(T) >= {"var[1]", "h2[1]", "enrichment[1]", "enrichment[0]", "h2"}
    # the simulated truth really is enriched: 20% of the SNPs carry most of the variance
    assert T["enrichment[1]"] > 3 and T["enrichment[0]"] < 0.5
    for name in ("var[0]", "var[1]", "h2[1]", "enrichment[0]", "enrichment[1]"):
        est, se = res.params[name]
        assert abs(est - T[name]) < 3 * se, (name, est, se, T[name])
    est1, se1 = res.params["enrichment[1]"]
    assert est1 > 1 and est1 - 2 * se1 > 1 or est1 > 2           # enriched, clearly above 1
    # truth equals the direct computation from Truth
    tr = cohort.truth("y")
    assert T["h2"] == pytest.approx(tr.genic_var_A["y"] / tr.var_y["y"], rel=0.02)
    # without counts there is no enrichment (Falconer says why)
    plain = greml(res.raw and cohort.phenotype("y"), list(cohort.grm_partition(part_labels)))
    assert "enrichment[1]" not in plain.params
    with pytest.raises(ValueError, match="stands alone"):
        greml(cohort, "y", components=("snp", "snp_partition"), partition=part_labels)
    with pytest.raises(ValueError, match="needs partition"):
        greml(cohort, "y", components="snp_partition")
    with pytest.raises(ValueError, match="partition= is used"):
        greml(cohort, "y", components="snp", partition=part_labels)
    he_like = cohort_truth(cohort, "y", ("snp_partition",), [], None)
    assert he_like is None


def test_partition_truth_at_current_or_reference_frequencies():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, sites=ANN, name="enr"), psg.Additive(var=0.1, name="bg"),
               psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.uniform(M, n_chrom=3, morgans=3.0),
                         founders=psg.founders.Independent(n=150), traits=arch, seed=4).run(3)
    cohort = pop.cohort()                 # drifted: its frequencies differ from the founders'
    part = cohort.grm_partition(ANN.astype(int))
    cur = cohort_truth(cohort, "y", ("snp_partition",), [], part)
    assert cur == cohort_truth(cohort, "y", ("snp_partition",), [], part, freq="current")
    ref = cohort_truth(cohort, "y", ("snp_partition",), [], part, freq="reference")
    # by hand: V_k = sum 2 p (1 - p) b^2 over the class's causal sites, p the cohort's own frequency
    T = cohort.truth("y")
    s, b = T.effects_A["y"]
    p_cur = cohort.view(s).freq
    p_ref = np.asarray(T.p0)[s]
    cls = ANN[s]
    for p, out in ((p_cur, cur), (p_ref, ref)):
        v = 2 * p * (1 - p) * b * b
        assert out["var[1]"] == pytest.approx(v[cls].sum()) and out["var[0]"] == pytest.approx(v[~cls].sum())
    assert cur["var[1]"] != pytest.approx(ref["var[1]"], rel=1e-9)   # sampling moved the frequencies
    with pytest.raises(ValueError, match="freq is"):
        cohort_truth(cohort, "y", ("snp_partition",), [], part, freq="founder")
