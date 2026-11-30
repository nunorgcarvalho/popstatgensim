"""Tests of the plain analysis records (cohort/records.py)."""

import gzip

import numpy as np
import pytest

from popstatgensim.cohort import GRM, LDBlocks, LDScores, SumStats, intersect, load, site_names


def _grm(n=7, seed=0, label="snp"):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 20))
    return GRM(X @ X.T / 20, 20, np.arange(10, 10 + n), label)


def _sumstats(site, seed=0):
    rng = np.random.default_rng(seed)
    m = len(site)
    return SumStats(site=site, chrom=np.ones(m, int), pos_bp=np.asarray(site) * 100, beta=rng.normal(size=m),
                    se=rng.uniform(0.1, 0.2, m), n=500, freq=rng.uniform(0.1, 0.9, m), trait="y")


def _ldblocks(site, sizes, seed=0, freq=True):
    rng = np.random.default_rng(seed)
    blocks, at = [], 0
    for w in sizes:
        X = rng.standard_normal((50, w))
        blocks.append((slice(at, at + w), np.corrcoef(X, rowvar=False).reshape(w, w).astype(np.float32)))
        at += w
    return LDBlocks(site=site, blocks=blocks, n_ref=50, freq=rng.uniform(0.1, 0.9, len(site)) if freq else None)


# ---- GRM ----
def test_grm_validation():
    with pytest.raises(ValueError, match="square"):
        GRM(np.zeros((2, 3)), 1)
    with pytest.raises(ValueError, match="symmetric"):
        GRM(np.array([[1.0, 0.5], [0.0, 1.0]]), 1)
    with pytest.raises(ValueError, match="individuals"):
        GRM(np.eye(3), 1, [0, 1])
    with pytest.raises(ValueError, match="duplicates"):
        GRM(np.eye(3), 1, [0, 1, 1])
    with pytest.raises(ValueError, match="label"):
        GRM(np.eye(3), 1, label="a.b")
    g = GRM(np.eye(3, dtype=np.float32), 5)
    assert g.K.dtype == np.float32 and g.individuals.tolist() == [0, 1, 2] and g.label == "snp"


def test_grm_subset_reorders_by_global_index():
    g = _grm()
    s = g.subset([14, 11, 12])
    assert s.individuals.tolist() == [14, 11, 12]
    assert np.array_equal(s.K, g.K[np.ix_([4, 1, 2], [4, 1, 2])])
    with pytest.raises(ValueError, match="not in the record"):
        g.subset([3])


def test_grm_npz_round_trip(tmp_path):
    g = _grm(label="ibd")
    g.save(tmp_path / "g.npz")
    for h in (GRM.load(tmp_path / "g.npz"), load(tmp_path / "g.npz")):
        assert np.array_equal(h.K, g.K) and h.n_sites == g.n_sites and h.label == "ibd"
        assert np.array_equal(h.individuals, g.individuals)
    with pytest.raises(ValueError, match="not a SumStats"):
        SumStats.load(tmp_path / "g.npz")


def test_grm_gcta_export_reads_back(tmp_path):
    g = _grm()
    paths = g.to_gcta(tmp_path / "x")
    assert [p.split("x")[-1] for p in paths] == [".grm.bin", ".grm.N.bin", ".grm.id"]
    n = g.n
    # layout: lower triangle including the diagonal, row by row, float32
    tri = np.fromfile(paths[0], dtype=np.float32)
    assert tri.size == n * (n + 1) // 2
    assert tri[0] == np.float32(g.K[0, 0])
    assert np.array_equal(tri[1:3], g.K[1, :2].astype(np.float32))
    assert np.all(np.fromfile(paths[1], dtype=np.float32) == 20)
    with open(paths[2]) as f:
        assert f.readline().split() == ["10", "10"]
    h = GRM.from_gcta(tmp_path / "x")
    assert np.allclose(h.K, g.K, atol=1e-6) and h.n_sites == 20
    assert np.array_equal(h.individuals, g.individuals)


# ---- SumStats ----
def test_sumstats_validation_and_z():
    s = _sumstats([1, 4, 9])
    assert np.allclose(s.z, s.beta / s.se)
    assert s.n.tolist() == [500.0] * 3 and s.a1 == "A" and s.a2 == "C"
    with pytest.raises(ValueError, match="increasing"):
        _sumstats([4, 1, 9])
    with pytest.raises(ValueError, match="entries"):
        SumStats(site=[1, 2], chrom=[1, 1], pos_bp=[1, 2], beta=[0.1], se=[1, 1], n=1, freq=[0.5, 0.5])


def test_sumstats_subset_align_intersect():
    s = _sumstats(np.arange(0, 20, 2))
    t = _sumstats(np.arange(0, 20, 3), seed=1)
    a, b = s.align(t)
    assert a.site.tolist() == b.site.tolist() == [0, 6, 12, 18]
    assert np.array_equal(a.beta, s.beta[[0, 3, 6, 9]])
    ld = _ldblocks(np.arange(0, 20, 1), [8, 12])
    a2, b2, ld2 = intersect(s, t, ld)
    assert ld2.site.tolist() == [0, 6, 12, 18]
    assert [sl for sl, _ in ld2.blocks] == [slice(0, 2), slice(2, 4)]
    assert np.array_equal(ld2.blocks[1][1], ld.blocks[1][1][np.ix_([4, 10], [4, 10])])
    assert np.array_equal(ld2.freq, ld.freq[[0, 6, 12, 18]])
    assert intersect(s, s)[0] is s


def test_sumstats_npz_round_trip(tmp_path):
    s = _sumstats([3, 5, 8])
    s.save(tmp_path / "s.npz")
    r = load(tmp_path / "s.npz")
    for k in ("site", "chrom", "pos_bp", "beta", "se", "z", "n", "freq"):
        assert np.array_equal(getattr(r, k), getattr(s, k))
    assert (r.design, r.trait, r.a1, r.a2) == ("population", "y", "A", "C")
    s2 = SumStats(site=[1], chrom=[1], pos_bp=[1], beta=[0.0], se=[1.0], n=[10], freq=[0.5])
    s2.save(tmp_path / "s2.npz")
    assert SumStats.load(tmp_path / "s2.npz").trait is None


@pytest.mark.parametrize("name", ["s.sumstats", "s.sumstats.gz"])
def test_sumstats_ldsc_export(tmp_path, name):
    s = _sumstats([3, 5, 8])
    s.to_ldsc(tmp_path / name)
    opener = gzip.open if name.endswith(".gz") else open
    with opener(tmp_path / name, "rt") as f:
        lines = [line.rstrip("\n").split("\t") for line in f]
    assert lines[0] == ["SNP", "A1", "A2", "N", "Z"]
    assert [row[0] for row in lines[1:]] == ["s3", "s5", "s8"]
    assert np.allclose([float(row[4]) for row in lines[1:]], s.z)
    assert {row[1] for row in lines[1:]} == {"A"}


def test_site_names():
    assert site_names([0, 12]).tolist() == ["s0", "s12"]


# ---- LDScores ----
def test_ldscores_subset_and_round_trip(tmp_path):
    L = LDScores(site=[2, 4, 6], l2=np.array([[1.0, 0.5], [2.0, 0.1], [3.0, 0.0]]), m_total=[100, 40],
                 m_common=80, window_cm=1.0, n_ref=300)
    assert L.m_common.tolist() == [80.0, 80.0]
    s = L.subset([6, 2])
    assert s.site.tolist() == [2, 6] and s.l2[:, 0].tolist() == [1.0, 3.0]
    assert s.m_total.tolist() == [100.0, 40.0]
    assert L.annot_names == ["annot1", "annot2"] and L.n_annot == 2
    assert s.annot_names == ["annot1", "annot2"]
    L.save(tmp_path / "l.npz")
    r = load(tmp_path / "l.npz")
    assert np.array_equal(r.l2, L.l2) and r.n_ref == 300 and r.window_cm == 1.0
    assert r.annot_names == ["annot1", "annot2"]
    named = LDScores(site=[1, 2], l2=np.ones((2, 2)), m_total=2, m_common=2, window_cm=1, n_ref=5,
                     annot_names=["coding", "other"])
    named.save(tmp_path / "n.npz")
    assert load(tmp_path / "n.npz").annot_names == ["coding", "other"]
    with pytest.raises(ValueError, match="distinct"):
        LDScores(site=[1], l2=np.ones((1, 2)), m_total=1, m_common=1, window_cm=1, n_ref=5,
                 annot_names=["x", "x"])
    one = LDScores(site=[1, 2], l2=[1.0, 2.0], m_total=10, m_common=8, window_cm=1, n_ref=5)
    assert one.m_total == 10.0 and one.annot_names is None and one.n_annot == 1
    one.save(tmp_path / "o.npz")
    assert load(tmp_path / "o.npz").annot_names is None
    with pytest.raises(ValueError, match="scalar"):
        LDScores(site=[1, 2], l2=[1.0, 2.0], m_total=[10, 2], m_common=8, window_cm=1, n_ref=5)


# ---- LDBlocks ----
def test_ldblocks_validation():
    with pytest.raises(ValueError, match="partition"):
        LDBlocks(site=[1, 2, 3], blocks=[(slice(1, 3), np.eye(2))], n_ref=5)
    with pytest.raises(ValueError, match="cover 2 of the 3"):
        LDBlocks(site=[1, 2, 3], blocks=[(slice(0, 2), np.eye(2))], n_ref=5)
    with pytest.raises(ValueError, match="matrix is"):
        LDBlocks(site=[1, 2, 3], blocks=[(slice(0, 3), np.eye(2))], n_ref=5)


def test_ldblocks_round_trip(tmp_path):
    ld = _ldblocks(np.arange(5, 15), [3, 7])
    ld.save(tmp_path / "b.npz")
    r = load(tmp_path / "b.npz")
    assert r.n_blocks == 2 and [sl for sl, _ in r.blocks] == [slice(0, 3), slice(3, 10)]
    for (_, a), (_, b) in zip(ld.blocks, r.blocks):
        assert a.dtype == b.dtype == np.float32 and np.array_equal(a, b)
    assert np.array_equal(r.freq, ld.freq)
    ld_nf = _ldblocks(np.arange(4), [4], freq=False)
    ld_nf.save(tmp_path / "c.npz")
    assert LDBlocks.load(tmp_path / "c.npz").freq is None


def test_ldblocks_subset_drops_empty_blocks():
    ld = _ldblocks(np.arange(10), [3, 3, 4])
    s = ld.subset([0, 2, 7, 9])
    assert s.n_blocks == 2 and s.site.tolist() == [0, 2, 7, 9]
    assert np.array_equal(s.blocks[1][1], ld.blocks[2][1][np.ix_([1, 3], [1, 3])])
