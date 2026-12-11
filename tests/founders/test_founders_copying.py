"""Copying founders: kernel oracle, r^2 decay, frequencies, regional variation, LD Scores."""

import numpy as np
import pytest
from helpers.founders_reference import copy_read_reference, r2_at_lag

from popstatgensim.founders import (
    Copying,
    Independent,
    Structured,
    expected_ld_score,
    expected_r2,
)
from popstatgensim.genome import GenomeMap

BASE = Independent(n=1000, afs=("uniform", 0.2, 0.8))


def test_copy_read_matches_reference():
    """The kernel, on any window, against a plain Python walk of the same streams."""
    from popstatgensim.founders.kernels import copy_read

    rng = np.random.default_rng(0)
    m, P, n_leaves, k = 60, 5, 3, 9
    p = -np.expm1(-rng.exponential(0.3, m))
    p[[0, 25]] = 1.0                                     # chromosome starts
    p[[1, 30]] = [0.0, 1e-6]                             # no and almost no switches
    thr = np.minimum(np.floor(p * 2.0**53), 2.0**53).astype(np.uint64)
    panel = rng.integers(0, 2, (P * n_leaves, m), dtype=np.uint8)
    row_leaf = np.array([0, 0, 1, 1, 2, 2, -1, -1, -1], dtype=np.int64)
    row_adm = np.array([-1] * 6 + [0, 1, 2], dtype=np.int64)
    cumq = np.cumsum(rng.dirichlet(np.ones(n_leaves), size=3), axis=1)
    seed = 12345
    ov_idx = np.full(m, -1, dtype=np.int64)
    ov_idx[[3, 4, 26, 40]] = np.arange(4)                # overlay sites
    ov_thr = np.floor(rng.random((n_leaves, 4)) * 2.0**53).astype(np.uint64)
    want = copy_read_reference(np.arange(k), 0, m, thr, ov_idx, ov_thr, panel, row_leaf,
                               row_adm, cumq, P, seed)
    rows = np.array([1, 4, 7, 8], dtype=np.int64)
    for a, b in [(0, 7), (7, 20), (20, 41), (41, 60), (3, 9), (50, 51), (26, 60)]:
        out = np.empty((rows.size, b - a), np.uint8)
        copy_read(rows, np.int64(a), np.int64(b), thr, ov_idx, ov_thr, panel, row_leaf,
                  row_adm, cumq,
                  np.int64(P), np.uint64(seed), out)
        assert np.array_equal(out, want[rows, a:b]), (a, b)


def test_lazy_equals_eager_in_any_order():
    from popstatgensim.founders.copying import CopyingHaplotypes

    m = GenomeMap.uniform(3000, n_chrom=3, morgans=3.0)
    c = Copying(base=Independent(n=50), panel_size=6, switches_per_morgan=50.0)
    eager = c.generate(m, np.random.default_rng(1)).haplotypes.block(0, m.n_sites)
    lazy = c.generate(m, np.random.default_rng(1), lazy=True).haplotypes
    assert isinstance(lazy, CopyingHaplotypes) and lazy.lazy
    assert lazy.nbytes < 100_000                   # panels and tables, not the alleles
    rows = np.array([5, 3, 3, 77])
    assert np.array_equal(lazy.block(1500, 1700, rows), eager[rows, 1500:1700])
    assert np.array_equal(lazy.block(100, 200, rows), eager[rows, 100:200])
    sites = np.array([2999, 5, 1000, 1001, 1999])
    assert np.array_equal(lazy.take(sites, rows), eager[rows][:, sites])
    win = [lazy.block(a, min(a + 128, 3000), rows) for a in range(0, 3000, 128)]
    assert np.array_equal(np.concatenate(win, axis=1), eager[rows])
    assert np.allclose(lazy.allele_freq(), eager.mean(axis=0))
    assert np.array_equal(lazy.materialize(packed=False).block(0, 3000), eager)


@pytest.mark.parametrize("sparse_gap", [0, 4, 10**9])
def test_take_matches_eager_on_scattered_sites(monkeypatch, sparse_gap):
    """`take` walks between near sites and looks back across far ones (forward walk), or looks
    back from every site (backward walk; ``sparse_gap`` 0 always, 10**9 never): same alleles
    either way, with overlay sites, admixed haplotypes, repeated and unsorted sites and rows."""
    from popstatgensim.founders import copying

    monkeypatch.setattr(copying, "_SPARSE_GAP", sparse_gap)
    m = GenomeMap.uniform(4000, n_chrom=3, morgans=3.0)
    base = Structured.islands(2, 40, 0.1, admixture=np.array([[0.5, 0.5]]))
    c = Copying(base=base, panel_size=6, switches_per_morgan=50.0, overlay_maf=0.2)
    eager = c.generate(m, np.random.default_rng(2)).haplotypes.block(0, m.n_sites)
    lazy = c.generate(m, np.random.default_rng(2), lazy=True).haplotypes
    rng = np.random.default_rng(5)
    k = eager.shape[0]
    for n_sites in (1, 7, 60, 900, 4000):
        sites = rng.choice(m.n_sites, n_sites)
        for rows in (None, rng.choice(k, 9), np.arange(3, k - 2)):
            want = eager[:, sites] if rows is None else eager[rows][:, sites]
            assert np.array_equal(lazy.take(sites, rows), want)
            ss = np.sort(sites)
            want = eager[:, ss] if rows is None else eager[rows][:, ss]
            assert np.array_equal(lazy.take(ss, rows), want)


def test_bulk_keep_after_whole_matrix_read():
    """After reads worth the whole matrix the alleles are kept packed (within the bound) and
    served from there; without room (bound 0 or too small) reads keep copying."""
    m = GenomeMap.uniform(3000, n_chrom=3, morgans=3.0)
    c = Copying(base=Independent(n=60), panel_size=6, switches_per_morgan=50.0)
    eager = c.generate(m, np.random.default_rng(4)).haplotypes.block(0, m.n_sites)
    sites = np.arange(0, 3000, 3)
    for bound, kept in ((2**20, True), (0, False), (100, False)):
        lazy = c.generate(m, np.random.default_rng(4), lazy=True).haplotypes
        lazy.bulk_bytes = bound
        for _ in range(4):
            assert np.array_equal(lazy.block(0, 3000), eager)
            assert np.array_equal(lazy.take(sites, np.array([7, 2, 2])), eager[[7, 2, 2]][:, sites])
            assert np.array_equal(lazy.block(10, 900, np.arange(5, 40)), eager[5:40, 10:900])
        assert lazy.bulk == kept
    assert lazy.nbytes < 100_000


def test_r2_decays_as_expected():
    """E[r^2](d) = exp(-2 rho d) / (P - 1) within a deme."""
    m = GenomeMap.uniform(10_000, n_chrom=1, morgans=1.0)
    c = Copying(base=BASE, panel_size=8, switches_per_morgan=100.0)
    h = c.generate(m, np.random.default_rng(0)).haplotypes.block(0, m.n_sites)
    # lags of 0.01 to 2 cM (rho d from 0.01 to 2); single-seed relative spread is 1-2%
    for lag, tol in [(1, 0.075), (20, 0.075), (50, 0.075), (200, 0.12)]:
        r2, _ = r2_at_lag(h, lag)
        want = expected_r2(m.pos_cm[lag] - m.pos_cm[0], 8, 100.0)
        assert abs(r2.mean() / want - 1) < tol, (lag, r2.mean(), want)
    assert np.isclose(c.expected_r2(0.0), 1 / 7) and np.isclose(c.r2_decay_cm, 0.5)
    assert np.isclose(c.expected_r2(c.r2_decay_cm), np.exp(-1) / 7)


def test_frequencies_preserved_in_expectation():
    """Founder frequencies are the panel's: mean p, variance p(1-p)(1/P + (1-1/P)/K)."""
    m = GenomeMap.uniform(10_000, n_chrom=2, morgans=1.0)
    c = Copying(base=BASE, panel_size=8, switches_per_morgan=100.0)
    f = c.generate(m, np.random.default_rng(1))
    p = BASE.leaf_freq(m.n_sites, np.random.default_rng(1))[0]   # the same leaf frequencies
    v = p * (1 - p) * (1 / 8 + (7 / 8) / 2000)
    d = f.realized_freq() - p        # realized: p0 (freq) is now the base's root frequency
    assert abs(d.mean()) < 8 * np.sqrt(v.mean() / m.n_sites)
    assert abs(np.mean(d ** 2) / v.mean() - 1) < 0.06
    assert np.array_equal(f.freq, BASE.root_freq(m.n_sites, np.random.default_rng(1)))
    assert np.all(f.site_attrs["switch_rate"] == 100.0)


def test_layout_matches_base():
    base = Structured.grid(2, 2, 30, [0.1], admixture=("dirichlet", 1.0), n_admixed=5)
    m = GenomeMap.uniform(64)
    a = base.generate(m, np.random.default_rng(4))
    b = Copying(base=base, panel_size=4).generate(m, np.random.default_rng(4))
    assert a.deme_names == b.deme_names and np.array_equal(a.deme, b.deme)
    assert a.attrs.keys() == b.attrs.keys()
    for key in a.attrs:
        assert np.array_equal(a.attrs[key], b.attrs[key], equal_nan=True)


def test_chromosomes_are_copied_independently():
    """No switches within chromosomes (rho = 0): r^2 = 1/(P-1) inside, ~0 across boundaries."""
    m = GenomeMap.uniform(200 * 10, n_chrom=200, morgans=20.0)
    c = Copying(base=BASE, panel_size=6, switches_per_morgan=0.0)
    h = c.generate(m, np.random.default_rng(2)).haplotypes.block(0, m.n_sites)
    r2, idx = r2_at_lag(h, 1)
    across = m.chrom[idx] != m.chrom[idx + 1]
    assert abs(r2[~across].mean() * 5 - 1) < 0.1
    assert abs(r2[across].mean()) < 6 * np.sqrt(2) / 2000 / np.sqrt(across.sum()) + 1e-3


def test_long_gaps_use_dense_events():
    """Gaps with many expected switches (here ~20 per gap) behave like fresh copies."""
    m = GenomeMap.uniform(2000, n_chrom=1, morgans=1.0)
    c = Copying(base=BASE, panel_size=8, switches_per_morgan=40_000.0)
    _, lam = c.switch_process(m, np.random.default_rng(0))
    assert np.all(lam[1:] > 1.0)
    f = c.generate(m, np.random.default_rng(3))
    r2, _ = r2_at_lag(f.haplotypes.block(0, m.n_sites), 1)
    assert abs(r2.mean()) < 0.002
    # a mixed map: some gaps short (Poisson events), some long (dense events)
    pos = np.cumsum(np.where(np.arange(2000) % 2, 0.001, 0.5))
    mix = GenomeMap.from_arrays(np.zeros(2000, np.int32), (pos * 1e4).astype(np.int64), pos)
    c = Copying(base=BASE, panel_size=8, switches_per_morgan=400.0)
    h = c.generate(mix, np.random.default_rng(5)).haplotypes.block(0, 2000)
    r2, idx = r2_at_lag(h, 1)
    short = np.diff(pos)[idx] < 0.01
    assert abs(r2[short].mean() * 7 - 1) < 0.1 and abs(r2[~short].mean()) < 0.005


def test_switch_process_regions():
    m = GenomeMap.uniform(20_000, n_chrom=4, morgans=40.0)       # 4 x 1000 cM, 400 regions
    c = Copying(base=BASE, switches_per_morgan=10.0, rate_variation=0.8, region_cm=10.0)
    rate, lam = c.switch_process(m, np.random.default_rng(0))
    region = m.chrom * 1000 + (m.pos_cm // 10).astype(int)
    per = np.array([np.unique(rate[region == r]) for r in np.unique(region)])
    assert per.shape[1] == 1                         # constant within a region
    mult = per[:, 0] / 10.0
    assert abs(mult.mean() - 1) < 6 * 0.8 / np.sqrt(mult.size)
    assert abs(np.log(mult).std() - np.sqrt(np.log1p(0.64))) < 0.1
    starts = np.r_[True, m.chrom[1:] != m.chrom[:-1]]
    assert np.all(np.isinf(lam[starts])) and np.all(np.isfinite(lam[~starts]))
    # total expected switches per chromosome = rho * integral of the multiplier over the map
    inner = ~starts
    expect = 10.0 * (np.diff(m.pos_cm)[inner[1:]] / 100 * rate[1:][inner[1:]] / 10.0).sum()
    assert np.isclose(lam[inner].sum(), expect, rtol=0.01)


def test_regional_variation_drives_ld():
    """Within region r the r^2 at distance d is exp(-2 rho m_r d) / (P - 1)."""
    m = GenomeMap.uniform(10_000, n_chrom=1, morgans=1.0)
    c = Copying(base=Independent(n=500, afs=("uniform", 0.2, 0.8)), panel_size=8,
                switches_per_morgan=200.0, rate_variation=1.0, region_cm=10.0)
    f = c.generate(m, np.random.default_rng(0))
    rate = f.site_attrs["switch_rate"]
    lag = 50
    r2, idx = r2_at_lag(f.haplotypes.block(0, m.n_sites), lag)
    reg = (m.pos_cm[idx] // 10).astype(int)
    same = reg == (m.pos_cm[idx + lag] // 10).astype(int)
    want = np.exp(-2 * rate[idx] * (m.pos_cm[lag] - m.pos_cm[0]) / 100) / 7
    obs = np.array([r2[same & (reg == r)].mean() for r in range(10)])
    exp = np.array([want[same & (reg == r)].mean() for r in range(10)])
    assert np.corrcoef(obs, exp)[0, 1] > 0.95
    assert abs(obs.sum() / exp.sum() - 1) < 0.1


def test_mean_ld_score_matches_expectation():
    m = GenomeMap.uniform(4000, n_chrom=1, morgans=1.0)
    c = Copying(base=BASE, panel_size=16, switches_per_morgan=100.0)
    h = c.generate(m, np.random.default_rng(0)).haplotypes.block(0, m.n_sites).astype(float)
    sd = h.std(axis=0)
    keep = sd > 0
    z = (h[:, keep] - h[:, keep].mean(axis=0)) / sd[keep]
    k = z.shape[0]
    r2 = (z.T @ z / k) ** 2
    r2 = r2 - (1 - r2) / (k - 2)
    np.fill_diagonal(r2, 1.0)
    pos = m.pos_cm[keep]
    inside = np.abs(pos[:, None] - pos[None, :]) <= 1.0
    ld = (r2 * inside).sum(axis=1)
    interior = (pos > 1.0) & (pos < pos[-1] - 1.0)
    # exact expectation for these sites: the sum of expected_r2 over the window
    d = np.abs(m.pos_cm[:, None] - m.pos_cm[None, :])[np.ix_(keep, keep)]
    want = (np.where(inside, expected_r2(d, 16, 100.0), 0).sum(axis=1)
            - expected_r2(0.0, 16, 100.0) + 1.0)
    assert abs(ld[interior].mean() / want[interior].mean() - 1) < 0.03
    # the closed form (integral over a continuous density) is within a few percent
    assert abs(c.expected_ld_score(m) / want[interior].mean() - 1) < 0.04


def test_expected_ld_score_formula():
    # rho -> 0: every site in the window has r^2 = 1/(P-1)
    assert np.isclose(expected_ld_score(11, 0.0, 1000.0, window_cm=2.0), 1 + 2 * 1000 * 0.02 / 10)
    rho, P, delta, W = 50.0, 9, 5000.0, 0.01
    assert np.isclose(expected_ld_score(P, rho, delta, window_cm=1.0),
                      1 + delta * (1 - np.exp(-2 * rho * W)) / (rho * (P - 1)))
    # rate variation: quadrature against a Monte Carlo average over the lognormal multiplier
    v = 0.7
    s2 = np.log1p(v * v)
    mult = np.exp(np.sqrt(s2) * np.random.default_rng(0).standard_normal(400_000) - s2 / 2)
    mc = np.mean(delta * (1 - np.exp(-2 * rho * mult * W)) / (rho * mult * (P - 1)))
    assert np.isclose(expected_ld_score(P, rho, delta, rate_variation=v) - 1, mc, rtol=0.01)


@pytest.mark.parametrize("target,decay,v", [(50.0, 0.5, 0.0), (20.0, 2.0, 0.5), (3.0, 0.05, 0.0)])
def test_for_targets(target, decay, v):
    m = GenomeMap.human_like(1_000_000)
    c = Copying.for_targets(BASE, m, mean_ld_score=target, r2_decay_cm=decay, rate_variation=v)
    assert isinstance(c, Copying) and c.panel_size >= 2 and c.rate_variation == v
    assert np.isclose(c.expected_ld_score(m), target, rtol=1e-6)
    assert 0.5 < c.r2_decay_cm / decay < 2.0
    assert Copying.from_dict(c.to_dict()) == c


def test_for_targets_out_of_reach():
    with pytest.raises(ValueError, match="largest"):
        Copying.for_targets(BASE, sites_per_morgan=1000.0, mean_ld_score=100.0, r2_decay_cm=0.01)
    with pytest.raises(ValueError, match="exactly one"):
        Copying.for_targets(BASE, mean_ld_score=10.0)


def test_needs_linked_map():
    with pytest.raises(ValueError, match="linked"):
        Copying(base=BASE).generate(GenomeMap.unlinked_sites(10), np.random.default_rng(0))


def test_admixed_founders_copy_from_their_sources():
    base = Structured.islands(2, 300, 0.3, admixture=np.tile([0.5, 0.5], (300, 1)))
    m = GenomeMap.uniform(3000, n_chrom=1, morgans=1.0)
    f = Copying(base=base, panel_size=16, switches_per_morgan=20.0).generate(
        m, np.random.default_rng(6))
    fr = f.deme_freq()
    mix = 0.5 * (fr[0] + fr[1])
    assert np.corrcoef(fr[2], mix)[0, 1] > 0.9
    assert abs(np.mean(fr[2] - mix)) < 0.01


def test_rare_variant_overlay():
    """Sites with root MAF below the cut are drawn independently at the leaf frequency: the
    spectrum's frequencies, no LD; the others are copied (D-0135)."""
    from helpers.founders_reference import r2_at_lag

    base = Independent(n=3000, afs=("uniform", 0.0, 0.2))
    m = GenomeMap.uniform(4000, n_chrom=1, morgans=0.04)     # 0.001 cM apart
    c = Copying(base=base, panel_size=8, switches_per_morgan=100.0, overlay_maf="auto")
    assert c.overlay_cut == 1 / 16
    f = c.generate(m, np.random.default_rng(2))
    h = f.haplotypes.block(0, m.n_sites)
    ov = np.minimum(f.freq, 1 - f.freq) < 1 / 16
    assert 0.2 < ov.mean() < 0.4
    p = h.mean(axis=0)
    # overlay sites: realized = p0 within binomial noise; all polymorphic unless p0 is tiny
    z = (p[ov] - f.freq[ov]) / np.sqrt(f.freq[ov] * (1 - f.freq[ov]) / 6000 + 1e-12)
    assert abs(z.mean()) < 0.2 and np.std(z) < 1.3
    # copied sites keep r^2 ~ 1/(P - 1) between neighbors; overlay pairs have none
    r2, idx = r2_at_lag(h, 1)
    both_copied = ~ov[idx] & ~ov[idx + 1]
    both_ov = ov[idx] & ov[idx + 1]
    assert abs(r2[both_copied].mean() * 7 - 1) < 0.15
    assert abs(r2[both_ov].mean()) < 0.003
    lazy = c.generate(m, np.random.default_rng(2), lazy=True).haplotypes
    assert np.array_equal(lazy.block(1000, 1500, [5, 9]), h[[5, 9], 1000:1500])
    with pytest.raises(ValueError):
        Copying(base=base, overlay_maf="sometimes")


def test_polymorphic_stops_early_and_equals_frequencies():
    """`polymorphic` (rows read in growing slabs until both alleles are seen) is
    ``0 < allele_freq < 1`` at every site, rare overlay sites and fixed sites included, in any
    order and with repeats; served from the bulk keep it is the same."""
    base = Independent(n=1500, afs=("uniform", 0.0, 0.2))
    m = GenomeMap.uniform(3000, n_chrom=2, morgans=0.5)
    c = Copying(base=base, panel_size=8, switches_per_morgan=40.0, overlay_maf="auto")
    eager = c.generate(m, np.random.default_rng(3)).haplotypes.block(0, m.n_sites)
    p = eager.mean(axis=0)
    want_all = (p > 0) & (p < 1)
    assert 0 < want_all.mean() < 1                           # some sites are fixed
    rng = np.random.default_rng(1)
    for sites in (np.arange(m.n_sites), rng.choice(m.n_sites, 700), np.flatnonzero(~want_all)):
        lazy = c.generate(m, np.random.default_rng(3), lazy=True).haplotypes
        got = lazy.polymorphic(sites)
        assert got.dtype == bool and np.array_equal(got, want_all[sites])
        f = lazy.allele_freq(sites)
        assert np.array_equal(got, (f > 0) & (f < 1))
    lazy = c.generate(m, np.random.default_rng(3), lazy=True).haplotypes
    lazy.bulk_bytes = 2**24
    for _ in range(3):
        lazy.block(0, m.n_sites)
    assert lazy.bulk and np.array_equal(lazy.polymorphic(np.arange(m.n_sites)), want_all)
