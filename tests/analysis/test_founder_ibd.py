"""Analytic founder IBD from msprime coalescence rates (structured founders, Part C)."""
import numpy as np
import pytest

msprime = pytest.importorskip("msprime")

from popstatgensim.analysis import founder_ibd as F  # noqa: E402

BANDS = ((1.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, np.inf))


def closed_form(N, u, v, R=0.0):
    """One deme of N diploids: f(t) = a exp(-a t), a = 1/(2N); integral of
    a exp(-a t) 2(t+R) (exp(-2(t+R)u) - exp(-2(t+R)v)) dt."""
    a = 1.0 / (2 * N)

    def tail(x):
        if np.isinf(x):
            return 0.0
        c = a + 2 * x
        return 2 * a * np.exp(-2 * R * x) * (1 / c ** 2 + R / c)
    return tail(u) - tail(v)


def test_single_deme_matches_closed_form():
    N = 1000
    r = F.founder_ibd(msprime.Demography.isolated_model([N]), BANDS)
    want = [closed_form(N, lo / 100, hi / 100) for lo, hi in BANDS]
    assert np.allclose(r.segments[0, 0], want, rtol=1e-6)
    rR = F.founder_ibd(msprime.Demography.isolated_model([N]), BANDS, t_offset=30)
    wantR = [closed_form(N, lo / 100, hi / 100, R=30) for lo, hi in BANDS]
    assert np.allclose(rR.segments[0, 0], wantR, rtol=1e-6)
    assert np.allclose(r.per_person_pair, 4 * r.segments)
    # coverage: integral of f ((1 + lam u) e^{-lam u} - ...) = closed form via numerical check
    t = np.arange(0.5, 40000, 1.0)
    f = np.exp(-t / (2 * N)) / (2 * N)
    lam = 2 * t
    u, v = 0.02, 0.04
    cov = np.sum(f * ((1 + lam * u) * np.exp(-lam * u) - (1 + lam * v) * np.exp(-lam * v)))
    assert r.coverage[0, 0, 1] == pytest.approx(cov, rel=1e-3)


def test_finite_chromosome_counts():
    N = 500
    r_inf = F.founder_ibd(msprime.Demography.isolated_model([N]), BANDS)
    r_G = F.founder_ibd(msprime.Demography.isolated_model([N]), BANDS, genome_cm=[50.0, 100.0])
    # long chromosomes: about the per-Morgan count times the map length, plus end segments
    assert np.all(r_G.segments[0, 0] > 0)
    assert np.allclose(r_G.segments[0, 0, :2], 1.5 * r_inf.segments[0, 0, :2], rtol=0.06)
    # one constant coalescence time: (1 + lam (G - x)) e^{-lam x} counts exactly
    G, t = 1.0, 20.0
    lam = 2 * t
    expect = (1 + lam * (G - 0.02)) * np.exp(-lam * 0.02) - (1 + lam * (G - 0.04)) * np.exp(-lam * 0.04)
    got = F._tail_count(np.array([lam]), 0.02, G) - F._tail_count(np.array([lam]), 0.04, G)
    assert got[0] == pytest.approx(expect)


def test_island_model_fst_and_symmetry():
    N, m, d = 500, 0.001, 3
    dem = msprime.Demography.island_model([N] * d, migration_rate=m)
    out = F.deme_fst(dem)
    Tw, Tb = d * 2 * N, d * 2 * N + 1 / (2 * m)     # m per destination deme
    assert np.allclose(np.diag(out["T"]), Tw, rtol=0.01)
    assert out["T"][0, 1] == pytest.approx(Tb, rel=0.01)
    assert out["fst"][0, 1] == pytest.approx(1 - Tw / Tb, abs=0.01)
    r = F.founder_ibd(dem, ((2.0, 4.0), (4.0, np.inf)))
    assert np.allclose(r.segments, r.segments.transpose(1, 0, 2))
    assert np.all(r.segments[0, 0] > r.segments[0, 1])      # more IBD within demes
    a_i = np.array([1.0, 0.0, 0.0])
    assert np.allclose(r.expected(a_i, a_i), 4 * r.segments[0, 0])
    assert np.allclose(r.expected(np.tile(a_i, (2, 1)), np.eye(3)[[1, 2]]), 4 * r.segments[0, 1:])
    d_ = r.to_dict()
    assert d_["bands_cm"][-1] == [4.0, None]


def merged_segments(ts, max_time):
    """tskit's IBD segments with contiguous pieces of one pair and one MRCA node merged (tskit
    reports a segment per edge, so one ancestral segment can come in several pieces)."""
    ibd = ts.ibd_segments(max_time=max_time, store_segments=True)
    out = []
    for (a, b), segs in ibd.items():
        S = sorted((s.left, s.right, s.node) for s in segs)
        cur = list(S[0])
        for l, r, nd in S[1:]:
            if l == cur[1] and nd == cur[2]:
                cur[1] = r
            else:
                out.append((a, b, cur[1] - cur[0]))
                cur = [l, r, nd]
        out.append((a, b, cur[1] - cur[0]))
    return out


@pytest.mark.slow
def test_against_tskit_segments():
    """Two demes, Hudson coalescent: expected segments by band and deme pair against tskit's
    (merged) IBD segments. The exponential-length approximation (Palamara et al. 2012) misses
    recombinations whose lineage coalesces back into its own ancestor, which lengthens segments,
    so the tolerance is loose; the between/within contrast must match more closely."""
    N, m, n, M = 2000, 0.005, 30, 3.0
    dem = msprime.Demography.island_model([N, N], migration_rate=m)
    bands = ((2.0, 4.0), (4.0, np.inf))
    r = F.founder_ibd(dem, bands, genome_cm=M * 100)
    cnt = np.zeros((2, 2))
    for seed in (1, 2):
        ts = msprime.sim_ancestry(samples={"pop_0": n // 2, "pop_1": n // 2}, ploidy=2,
                                  demography=dem, sequence_length=M * 1e8,
                                  recombination_rate=1e-8, random_seed=seed,
                                  end_time=500)       # segments >= 2 cM are much younger
        pop = np.array([ts.node(u).population for u in range(ts.num_nodes)])
        for a, b, span in merged_segments(ts, max_time=400):
            L = span / 1e6
            k = 0 if 2 <= L < 4 else 1 if L >= 4 else -1
            if k >= 0:
                cnt[int(pop[a] != pop[b]), k] += 1
    pairs = np.array([2 * n * (n - 1) / 2, n * n]) * 2
    obs = cnt / pairs[:, None]
    exp = np.array([r.segments[0, 0], r.segments[0, 1]])
    ratio = obs / exp
    assert np.all((ratio > 0.75) & (ratio < 1.5)), ratio
    contrast_obs = obs[0] / obs[1]
    contrast_exp = exp[0] / exp[1]
    assert np.all(np.abs(contrast_obs / contrast_exp - 1) < 0.3), (contrast_obs, contrast_exp)
