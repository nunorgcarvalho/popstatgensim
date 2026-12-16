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
