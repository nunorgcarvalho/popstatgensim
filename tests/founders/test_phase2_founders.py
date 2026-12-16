"""Phase 2A validation tests for founders: PSGS-A6 (AmplifiedCoalescent), PSGS-A2, PSGS-A1."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.founders import AmplifiedCoalescent, Coalescent, amplify_coalescent


def test_amplified_coalescent_expands_panel_and_matches_analytical_kinship(monkeypatch, tmp_path):
    """PSGS-A6: AmplifiedCoalescent expands a small coalescent panel via k panmictic WF gens,
    refuses uk_fitted by default, and matches exact analytical extra background kinship."""
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(tmp_path))

    # Guardrail against accidental use with uk_fitted
    uk = Coalescent(samples={"UK": 100}, model="uk_fitted@1", runin=50.0,
                    chromosomes=("22",), genetic_map=None, length_bp=1e6,
                    recombination_rate=1e-8)
    with pytest.raises(ValueError, match="non-uk_fitted"):
        amplify_coalescent(uk, 400, amplify_generations=4)
    # Explicit override allowed
    uk_amp = amplify_coalescent(uk, 400, amplify_generations=4, allow_uk_fitted=True)
    assert uk_amp.n == 400

    # Non-uk_fitted stress-test panel: 200 -> 800 founders over k=4 gens
    base = Coalescent(
        samples={"pop": 200},
        handoff_size=2000.0,
        chromosomes=("1",),
        genetic_map=None,
        length_bp=10e6,
        recombination_rate=1e-8,
        mutation_rate=2e-8,
        recent_model=("dtwf", 20.0),
    )
    amp_final = amplify_coalescent(base, 800, amplify_generations=4, growth="final")
    rep_final = amp_final.kinship_report()
    assert rep_final["schedule"] == [200, 200, 200, 200, 800]
    assert rep_final["approx_k_over_2n_base"] == pytest.approx(4.0 / 400.0)
    assert rep_final["extra_kinship"] == pytest.approx(4.0 / 400.0, rel=0.05)

    amp = amplify_coalescent(base, 800, amplify_generations=4, growth="geometric")
    rep = amp.kinship_report()
    assert rep["schedule"][0] == 200 and rep["schedule"][-1] == 800
    assert 0.0 < rep["extra_kinship"] < rep["approx_k_over_2n_base"]
    # Round-trip serialization
    assert AmplifiedCoalescent.from_dict(amp.to_dict()) == amp

    mp, f = amp.make({"kind": "sites", "select": "sequence"}, np.random.default_rng(7))
    assert f.n == 800 and f.n_sites == mp.n_sites and f.n_sites > 50
    assert f.haplotypes.provenance["amplification"]["extra_kinship"] == rep["extra_kinship"]

    # Realized allele frequencies match decoded block
    blk = f.haplotypes.block(0, min(50, f.n_sites))
    np.testing.assert_allclose(f.realized_freq(np.arange(blk.shape[1])), blk.mean(axis=0))
    # take() matches block()
    sub = f.haplotypes.take(np.array([0, 3, 7]), rows=np.array([0, 5, 11]))
    np.testing.assert_array_equal(sub, blk[[0, 5, 11]][:, [0, 3, 7]])

    # Verify realized pairwise IBD kinship of the amplified mosaic matches analytical extra_kinship
    mos = f.haplotypes.mosaic
    # Sample origin at the midpoint tick for all 2*800 haplotypes
    mid_tick = mp.total_ticks // 2
    origins = np.empty(mos.n_haps, dtype=np.int32)
    for h in range(mos.n_haps):
        left, fnd = mos.segments(h)
        pos = int(np.searchsorted(left, mid_tick, side="right")) - 1
        origins[h] = fnd[pos]
    # Exact probability two alleles from distinct individuals share a base haplotype at mid_tick
    # Total pairs of alleles from distinct individuals: 2N(2N-1)/2 - N = 2N(N-1)
    # Count matching pairs among all haplotypes minus within-individual pairs
    cnts = np.bincount(origins, minlength=2 * base.n).astype(np.float64)
    total_matches = float((cnts * (cnts - 1.0) / 2.0).sum())
    within_matches = float((origins[0::2] == origins[1::2]).sum())
    distinct_pairs = 2.0 * amp.n * (amp.n - 1.0)
    realized_kinship = (total_matches - within_matches) / distinct_pairs
    # Analytical extra_kinship (~0.0056); 1-locus Monte Carlo SE is small for 800 diploids
    assert realized_kinship == pytest.approx(rep["extra_kinship"], rel=0.35, abs=0.002)

    # Full Population run using AmplifiedCoalescent works seamlessly
    pop = psg.Population(genome={"kind": "sites", "select": "sequence"}, founders=amp, seed=11)
    pop.run(2)
    assert pop.individuals.n == 3 * 800
    g = pop.genome.genotypes(pop.cohort().idx, np.arange(min(20, pop.map.n_sites)))
    assert g.shape == (800, min(20, pop.map.n_sites))


def test_split_ancestry_cache_and_mutation_scale_shortfall(monkeypatch, tmp_path):
    """PSGS-A2: split {anc_digest}.anc.tsz cache lets WGS reuse ancestry without re-running
    sim_ancestry, and mutation_scale enforces zero MAF/window shortfall (raise or fallback)."""
    from popstatgensim.founders.sites import ArrayShortfallError

    cache = tmp_path / "tscache"
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(cache))

    # 1. Run scaled view first -> populates .anc.tsz and mutated .tsz
    base = Coalescent(
        samples={"pop": 150},
        handoff_size=4000.0,
        chromosomes=("1",),
        genetic_map=None,
        length_bp=2e6,
        recombination_rate=1e-8,
        mutation_rate=2.36e-8,
        recent_model=("dtwf", 20.0),
        library_size=4,
        realization=0,
    )
    assert "mutation_scale" not in base.to_dict()
    assert "shortfall_policy" not in base.to_dict()
    scaled = base.replace(mutation_scale=0.25)
    assert scaled.to_dict()["mutation_scale"] == 0.25
    assert scaled.library_seed(0) == base.library_seed(0)

    mp_s, f_s = scaled.make({"kind": "sites", "select": "sequence"}, np.random.default_rng(1))
    anc_files = list(cache.glob("*.anc.tsz"))
    assert len(anc_files) == 1
    assert f_s.haplotypes.provenance["mutation_scale"] == 0.25
    assert f_s.haplotypes.provenance["ancestry_reused"] == []

    # 2. WGS (mutation_scale=1.0) MUST reuse .anc.tsz without calling simulate_ancestry
    called = []

    def _forbid_ancestry(self, seed, chrom):
        called.append((seed, chrom))
        raise AssertionError("simulate_ancestry must not be called on ancestry cache hit")

    monkeypatch.setattr(Coalescent, "simulate_ancestry", _forbid_ancestry)
    mp_w, f_w = base.make({"kind": "sites", "select": "sequence"}, np.random.default_rng(1))
    assert not called
    assert f_w.haplotypes.provenance["ancestry_reused"] == ["1"]
    assert mp_w.n_sites > 2.5 * mp_s.n_sites  # ~4x more mutations at full rate

    # 3. Severe mutation_scale=0.005 triggers ArrayShortfallError under default raise policy
    tiny = base.replace(mutation_scale=0.005)
    with pytest.raises(ArrayShortfallError, match="shortfall"):
        tiny.make({"kind": "sites", "select": "array"}, np.random.default_rng(1))

    # 4. shortfall_policy="fallback" falls back to mutation_scale=1.0 reusing ancestry
    # (on a sufficiently large sample/rate where mutation_scale=1.0 has no shortfall; here
    #  with n=150 fallback still returns a valid founder set with mutation_scale=1.0)
    fb = base.replace(mutation_scale=0.005, shortfall_policy="fallback")
    mp_fb, f_fb = fb.make({"kind": "sites", "select": "array"}, np.random.default_rng(1))
    assert "mutation_scale" not in f_fb.haplotypes.provenance
    assert mp_fb.n_sites > 0


def test_mutation_scale_array_validation_vs_full_rate(monkeypatch, tmp_path):
    """PSGS-A2 quantitative validation: array MAF histogram, spacing, LD decay, and mean LD
    score at mutation_scale=0.25 match mutation_scale=1.0 with zero bin shortfall."""
    from popstatgensim.founders.spectra import allele_spectrum

    cache = tmp_path / "tscache"
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(cache))

    # 3 Mb chromosome, N=3000 diploids (6000 haps so 1/6000 = 1.67e-4 populates bin 0
    # [0, 0.0002)), Ne=25000, mutation_rate=4e-8 -> zero shortfall in ALL 58 UKB array MAF bins
    # even at mutation_scale=0.25!
    full = Coalescent(
        samples={"pop": 3000},
        handoff_size=25_000.0,
        chromosomes=("1",),
        genetic_map=None,
        length_bp=3e6,
        recombination_rate=1e-8,
        mutation_rate=4e-8,
        recent_model=("dtwf", 20.0),
        library_size=2,
        realization=0,
    )
    scaled = full.replace(mutation_scale=0.25)

    mp_f, f_f = full.make({"kind": "sites", "select": "array"}, np.random.default_rng(1))
    mp_s, f_s = scaled.make({"kind": "sites", "select": "array"}, np.random.default_rng(1))
    # Zero shortfall asserted inside make() for scaled, and check report explicitly
    rep_s = f_s.haplotypes.provenance["sites"]["per_chromosome"][0]
    rep_f = f_f.haplotypes.provenance["sites"]["per_chromosome"][0]
    assert rep_s["shortfall"] == 0 and rep_s["window_shortfall"] == 0
    assert rep_f["shortfall"] == 0
    assert mp_s.n_sites == mp_f.n_sites

    # 1. Exact MAF histogram match
    sp = allele_spectrum("ukb_array")
    maf_f = np.minimum(f_f.freq, 1.0 - f_f.freq)
    maf_s = np.minimum(f_s.freq, 1.0 - f_s.freq)
    hist_f = np.histogram(maf_f, sp.edges)[0]
    hist_s = np.histogram(maf_s, sp.edges)[0]
    np.testing.assert_array_equal(hist_s, hist_f)

    # 2. Inter-site spacing distribution matches
    sp_f = np.diff(mp_f.pos_bp)
    sp_s = np.diff(mp_s.pos_bp)
    assert sp_s.mean() == pytest.approx(sp_f.mean(), rel=0.05)

    # 3. LD decay and mean LD score on a subset of 400 individuals match closely
    def _ld_summary(mp, fnd):
        H = fnd.haplotypes.block(0, mp.n_sites, rows=np.arange(800))
        G = (H[0::2] + H[1::2]).astype(np.float64)
        mu = G.mean(axis=0)
        sd = G.std(axis=0)
        ok = sd > 0
        Z = np.zeros_like(G)
        Z[:, ok] = (G[:, ok] - mu[ok]) / sd[ok]
        R = (Z.T @ Z) / G.shape[0]
        R2 = R * R
        mean_ld = float(R2.sum(axis=1).mean())
        pos = mp.pos_bp
        d = np.abs(pos[:, None] - pos[None, :])
        near = float(R2[(d > 0) & (d <= 25_000)].mean())
        mid = float(R2[(d > 25_000) & (d <= 100_000)].mean())
        return mean_ld, near, mid

    ld_f, near_f, mid_f = _ld_summary(mp_f, f_f)
    ld_s, near_s, mid_s = _ld_summary(mp_s, f_s)
    assert ld_s == pytest.approx(ld_f, rel=0.12)
    assert near_s == pytest.approx(near_f, rel=0.20)
    assert mid_s == pytest.approx(mid_f, rel=0.20)

