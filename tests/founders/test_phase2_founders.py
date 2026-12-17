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


def test_uk_fitted_v2_and_adaptive_dtwf_window_and_profile_panmictic_runin(monkeypatch, tmp_path):
    """PSGS-A1 unit tests: uk_handoff60@1 allows exact t=60 hand-off with preserved exponential epoch,
    shorter/adaptive dtwf_window modes work, and UK1900To1970 supports panmictic_runin + founder_n
    without changing any released profile digests."""
    from popstatgensim import profiles
    from popstatgensim.founders import histories as H

    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(tmp_path / "tscache"))

    # uk_fitted@1 backward compatibility untouched
    uk1 = Coalescent(samples={"UK": 100}, model="uk_fitted@1", runin=50, handoff_size=6e5)
    assert uk1.dtwf_window() == 200.0
    with pytest.raises(Exception, match="cut into its fitted epoch"):
        Coalescent(samples={"UK": 100}, model="uk_fitted@1", runin=60)

    # uk_handoff60@1 supports exact runin=60 with default 30-gen DTWF window and preserves fitted epoch
    uk2 = Coalescent(samples={"UK": 1000}, model="uk_handoff60@1", runin=60)
    assert uk2.dtwf_window() == 30.0
    dem2 = uk2.demography_model()
    dbg2 = dem2.debug()
    # At t=0 (60 gens ago): ~115,000; at t=144.6 (204.6 gens ago): ~9,279
    traj = dbg2.population_size_trajectory(np.array([0.0, 144.6]))[:, 0]
    assert traj[0] == pytest.approx(115_000.0, rel=1e-6)
    assert traj[1] == pytest.approx(9279.212349452768, rel=1e-4)

    # Adaptive DTWF window: stops when k_t / (2 N_t) < 0.02
    uk2_small = Coalescent(samples={"UK": 500}, model="uk_handoff60@1", runin=60,
                           recent_model=("dtwf", "adaptive"))
    uk2_large = Coalescent(samples={"UK": 50_000}, model="uk_handoff60@1", runin=60,
                           recent_model=("dtwf", "adaptive"))
    w_small = uk2_small.dtwf_window()
    w_large = uk2_large.dtwf_window()
    assert 10.0 <= w_small < w_large <= 200.0
    # Short mode and dtwf_window dict override
    assert Coalescent.from_dict({
        "samples": {"UK": 100}, "model": "uk_handoff60@1", "runin": 60, "dtwf_window": 25.0
    }).dtwf_window() == 25.0
    assert Coalescent(samples={"UK": 100}, model="uk_fitted@1", runin=50,
                      recent_model=("dtwf", "short")).dtwf_window() == 30.0
    assert Coalescent.from_dict({
        "samples": {"UK": 100}, "model": "uk_handoff60@1", "runin": 60, "dtwf_window": 0
    }).dtwf_window() is None

    # Profile integration: uk_1900_1970@5 released digest unchanged; panmictic_runin builds 2-phase
    # schedule (early panmictic WF -> geography start) and runs cleanly!
    p5 = profiles.population("uk_1900_1970@5")
    assert p5.problems() == []
    p_early = p5.modify(
        founders="coalescent",
        generations=12,
        panmictic_runin=6,
        founder_n=300,
        density=None,
        grid={"nx": 3, "ny": 3, "cell": 20.0, "origin": [0.0, 0.0]},
        coalescent={"model": "uk_handoff60@1", "deme": "UK", "runin": 60.0, "dtwf_window": 30.0,
                    "genetic_map": None, "length_bp": 5e5, "recombination_rate": 1e-8,
                    "chromosomes": ["1"]},
    )
    ps = p_early.spec(450, seed=5, genome={"kind": "sites", "select": "sequence"})
    assert len(ps.schedule) == 2
    assert ps.schedule[0].generations == 6 and ps.schedule[1].generations == 6
    assert ps.founders.dtwf_window() == 30.0
    pop = p_early.build(450, seed=5, genome={"kind": "sites", "select": "sequence"})
    assert pop.individuals.n_generations == 13
    assert pop.individuals.generation_sizes[0] == 300
    assert pop.individuals.generation_sizes[-1] == 450


def test_early_handoff_t60_dtwf30_vs_t36_dtwf200_mini_chromosome(monkeypatch, tmp_path):
    """PSGS-A1 quantitative mini-chromosome validation:
    compare t=60, dtwf=30 (24 panmictic WF + 36 forward = 60 gens) vs
    t=36, dtwf=200 (36 forward gens) on folded SFS, LD decay, mean LD score, IBD > 1 cM,
    plus 60-gen trace-back speed/RAM check with Phase 1 int32 holder."""
    import time
    from popstatgensim.genome.ibd import ibd_segments

    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(tmp_path / "tscache"))

    # Scaled mini-chromosome (10 Mb = 10 cM at 1e-8/bp) with UK-like exponential curve
    # scaled down to N(60)=1500 so 60-gen forward WF runs in seconds and BOTH paths share
    # identical effective population size history (N=1500 across 60->0, exponential 204.6->60).
    # Path A (t=60, dtwf=30) runs 60 forward WF gens; Path B (t=36, dtwf=200) runs msprime DTWF
    # across 60->36 + 36 forward WF gens.
    graph = {"time_units": "generations", "demes": [{"name": "UK", "epochs": [
        {"end_time": 920.0, "start_size": 2000.0},
        {"end_time": 204.6, "start_size": 1000.0, "end_size": 2000.0},
        {"end_time": 61.0, "start_size": 2000.0, "end_size": 1500.0},
        {"end_time": 60.0, "start_size": 1500.0},
        {"end_time": 36.0, "start_size": 1500.0},
        {"end_time": 0.0, "start_size": 1500.0},
    ]}]}
    f_60 = Coalescent(
        samples={"UK": 1500}, demography=graph, runin=60.0, handoff_size=1500.0,
        chromosomes=("1", "2", "3"), genetic_map=None, length_bp=4e6,
        recombination_rate=1e-8, mutation_rate=2.36e-8, recent_model=("dtwf", 30.0),
    )
    f_36 = Coalescent(
        samples={"UK": 1500}, demography=graph, runin=36.0, handoff_size=1500.0,
        chromosomes=("1", "2", "3"), genetic_map=None, length_bp=4e6,
        recombination_rate=1e-8, mutation_rate=2.36e-8, recent_model=("dtwf", 200.0),
    )

    t0 = time.perf_counter()
    pop60 = psg.Population(genome={"kind": "sites", "select": "sequence"}, founders=f_60, seed=101)
    pop60.run(60, structure=psg.Structure(sizes=(1500,)))
    t_run60 = time.perf_counter() - t0

    pop36 = psg.Population(genome={"kind": "sites", "select": "sequence"}, founders=f_36, seed=202)
    pop36.run(36, structure=psg.Structure(sizes=(1500,)))

    # Measure 60-gen trace-back time & mosaic memory on 300 census individuals
    idx60 = pop60.cohort().idx[:300]
    idx36 = pop36.cohort().idx[:300]
    t0 = time.perf_counter()
    mos60 = pop60.genome.mosaics(idx60)
    t_trace60 = time.perf_counter() - t0
    mos36 = pop36.genome.mosaics(idx36)
    assert mos60.n_haps == 600 and t_trace60 < 5.0 and t_run60 < 60.0

    def _metrics(pop, idx, mos):
        G = pop.genome.genotypes(idx).astype(np.float64)
        af = G.mean(axis=0) / 2.0
        maf = np.minimum(af, 1.0 - af)
        # Folded SFS for variants MAF >= 1% (avoids ultra-rare de novo mutations arising only
        # in the 24 coalescent gens 60->36 when forward de novo mutation is off)
        sfs_edges = np.array([0.01, 0.05, 0.15, 0.30, 0.5001])
        sfs = np.histogram(maf[maf >= 0.01], bins=sfs_edges)[0].astype(np.float64)
        sfs /= sfs.sum()
        # Common sites (MAF >= 0.05) for LD decay & mean LD score
        common = np.flatnonzero(maf >= 0.05)
        if common.size > 400:
            common = common[np.linspace(0, common.size - 1, 400, dtype=np.int64)]
        Gc = G[:, common]
        Zc = (Gc - Gc.mean(axis=0)) / Gc.std(axis=0)
        R2 = ((Zc.T @ Zc) / Gc.shape[0]) ** 2
        mean_ld = float(R2.sum(axis=1).mean())
        pos = pop.map.pos_bp[common]
        ch = pop.map.chrom[common]
        same_ch = ch[:, None] == ch[None, :]
        d = np.where(same_ch, np.abs(pos[:, None] - pos[None, :]), np.inf)
        ld_near = float(R2[(d > 0) & (d <= 50_000)].mean())
        ld_mid = float(R2[(d > 50_000) & (d <= 250_000)].mean())
        # IBD > 1 cM sharing across 150 pairs using traced mosaics
        tot_cm = 0.0
        for p_i in range(150):
            segs = ibd_segments(pop.map, mos, p_i, p_i + 150)
            if segs.length_cm.size:
                tot_cm += float(segs.length_cm[segs.length_cm >= 1.0].sum())
        ibd_cm_per_pair = tot_cm / 150.0
        return sfs, mean_ld, ld_near, ld_mid, ibd_cm_per_pair

    sfs60, ld60, near60, mid60, ibd60 = _metrics(pop60, idx60, mos60)
    sfs36, ld36, near36, mid36, ibd36 = _metrics(pop36, idx36, mos36)

    # Quantitative agreement between t=60/dtwf=30 and t=36/dtwf=200:
    # (pop60 traces 60 gens of IBD vs 36 gens in pop36, capturing extra deep 1-2 cM IBD)
    assert np.abs(sfs60 - sfs36).max() < 0.05
    assert ld60 == pytest.approx(ld36, rel=0.20)
    assert near60 == pytest.approx(near36, rel=0.25)
    assert mid60 == pytest.approx(mid36, rel=0.25)
    assert ibd60 >= 0.7 * ibd36 and ibd60 < 2.5 * max(ibd36, 0.2)


