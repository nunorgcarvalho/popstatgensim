"""Phase 2A validation tests for PSGS-A7 quantities: Hutchinson randomized mean_ld_score and
stratified site subsampling (max_sites) for by=site pooled claims."""

from __future__ import annotations

import time

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.quantities import evaluate
from popstatgensim.quantities.context import QuantityContext
from popstatgensim.quantities.site import stratified_site_subsample


def test_hutchinson_mean_ld_score_accuracy_and_speedup():
    """PSGS-A7: Hutchinson randomized mean_ld_score (ld_method='hutchinson', n_probes=100)
    is unbiased with ~1% relative SE vs exact r^2 and substantially faster at M=1200."""
    mp = psg.GenomeMap.uniform(1200, n_chrom=3, morgans=3.0)
    founders = psg.founders.Copying(
        base=psg.founders.Independent(n=400), panel_size=40, switches_per_morgan=8.0
    )
    pop = psg.Population(genome=mp, founders=founders, seed=7)
    pop.run(1)

    t0 = time.perf_counter()
    exact_rec = evaluate(pop, None, "mean_ld_score()")[0]
    t_exact = time.perf_counter() - t0

    t0 = time.perf_counter()
    hutch_rec = evaluate(pop, None, "mean_ld_score(; ld_method=hutchinson, n_probes=100)")[0]
    t_hutch = time.perf_counter() - t0

    exact_val = exact_rec.value
    assert exact_val > 2.0  # nontrivial LD from Copying founders
    # Single run with 100 probes should be within ~3% (SE ~ 1%)
    rel_err = abs(hutch_rec.value - exact_val) / exact_val
    rel_se = hutch_rec.se / exact_val
    assert rel_se < 0.025
    assert rel_err < 0.05
    assert hutch_rec.se_method == "analytic"

    # Multi-seed unbiasedness check (average over 8 independent probe seeds within 1%)
    vals = [
        evaluate(pop, None, f"mean_ld_score(; ld_method=hutchinson, n_probes=100, seed_key={k})")[0].value
        for k in range(8)
    ]
    assert np.mean(vals) == pytest.approx(exact_val, rel=0.015)

    # Reproducibility & validation
    again = evaluate(pop, None, "mean_ld_score(; ld_method=hutchinson, n_probes=100, seed_key=0)")[0]
    assert again.value == hutch_rec.value and again.se == hutch_rec.se
    with pytest.raises(ValueError, match="ld_method"):
        evaluate(pop, None, "mean_ld_score(; ld_method=bogus)")
    with pytest.raises(ValueError, match="n_probes"):
        evaluate(pop, None, "mean_ld_score(; ld_method=hutchinson, n_probes=1)")
    assert t_hutch < t_exact  # faster even at M=1200


def test_stratified_site_subsampling_for_by_site_pooled_claims():
    """PSGS-A7: max_sites= subsamples by (chromosome, MAF bin) proportionally, produces
    matching site labels across by=site and over=sites, matches full pooled mean, and speeds up."""
    mp = psg.GenomeMap.uniform(3000, n_chrom=3, morgans=3.0)
    pop = psg.Population(genome=mp, founders=psg.founders.Independent(n=250), seed=13)
    pop.run(1)

    ctx = QuantityContext(pop, pop.cohort().idx)
    all_sites = np.arange(mp.n_sites, dtype=np.int64)
    sub = stratified_site_subsample(ctx, all_sites, 600, seed_key=0)
    assert sub.size == 600
    assert np.all(np.diff(sub) > 0)
    # Proportional chromosome balance (1000 sites/chrom -> ~200 subsampled/chrom within ±2)
    ch_counts = np.bincount(mp.chrom[sub], minlength=3)
    np.testing.assert_allclose(ch_counts, [200, 200, 200], atol=2)
    # MAF spectrum preserved closely
    p_all = np.minimum(pop.p0, 1.0 - pop.p0)
    p_sub = np.minimum(pop.p0[sub], 1.0 - pop.p0[sub])
    assert p_sub.mean() == pytest.approx(p_all.mean(), rel=0.03)

    # Evaluate by=site with max_sites=600 vs full 3000 sites (and matching over=sites)
    t0 = time.perf_counter()
    full_rec = evaluate(pop, None, "var(x_m_std; by=site)")[0]
    t_full = time.perf_counter() - t0

    t0 = time.perf_counter()
    sub_rec = evaluate(pop, None, "var(x_m_std; by=site, max_sites=600)")[0]
    t_sub = time.perf_counter() - t0

    rhs_rec = evaluate(pop, None, "each(p*q / (2*p*q); over=sites, max_sites=600)")[0]
    assert len(sub_rec.value) == 600
    assert sub_rec.index["labels"] == rhs_rec.index["labels"]
    assert np.mean(sub_rec.value) == pytest.approx(np.mean(full_rec.value), rel=0.02)
    assert t_sub < t_full
