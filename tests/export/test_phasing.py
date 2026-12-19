"""The phasing-error model of exported haplotypes: realized rates, identity at rate 0, reproducible
streams, independence of block size, genotypes unchanged, and the manifest record."""

from __future__ import annotations

import json

import numpy as np
import pytest
from helpers.populations import simple_arch, small_population

from popstatgensim.export import (ExportContext, Layout, Missingness, Output, PhaseErrors,
                                  export_cohort)


@pytest.fixture(scope="module")
def cohort():
    pop = small_population(n=150, demes=1, structure=None, sites=400, n_chrom=2, generations=2,
                           traits=simple_arch(n_causal=40))
    return pop.cohort(generations=[1, 2])


def _ctx(cohort, tmp_path, seed=3, miss=0.0, **pe):
    lay = Layout(name="t", missingness=Missingness(genotype_max=miss),
                 phase_errors=PhaseErrors(**pe))
    return ExportContext(cohort, lay, tmp_path / "r", tmp_path / "t", seed)


def _observed(ctx, block_size=None):
    return np.concatenate([h for _, h in ctx.phased_blocks(block_size=block_size)], axis=2)


def _truth(ctx):
    return ctx.view.reader.haplotypes(ctx.view.sites).astype(np.int8)


def _swap_state(ctx, obs):
    """(n, m) bool: observed haplotype 0 differs from the true one, at heterozygous sites."""
    t = _truth(ctx)
    het = t[:, 0] != t[:, 1]
    return (obs[:, 0] != t[:, 0]) & het, het


def _transitions(ctx, obs):
    """Number of changes of swap state between consecutive heterozygous sites (per sample and
    chromosome) and the number of such consecutive pairs."""
    sw, het = _swap_state(ctx, obs)
    ch = npairs = 0
    for c in ctx.chromosomes():
        s = ctx.variants.slice_of(c)
        for i in range(ctx.n):
            st = sw[i, s][het[i, s]]
            ch += int((st[1:] != st[:-1]).sum())
            npairs += max(st.size - 1, 0)
    return ch, npairs


def test_rate_zero_is_identical_and_draws_nothing(cohort, tmp_path):
    ctx = _ctx(cohort, tmp_path, miss=0.05)
    assert not ctx.layout.phase_errors.active
    obs = _observed(ctx)
    t = _truth(ctx)
    miss = obs == -9
    assert miss.any()
    assert np.array_equal(np.where(miss, t, obs), t)
    assert ctx.phase_stats == {"het": 0, "switch": 0, "flip": 0}


@pytest.mark.parametrize("p", [0.05, 0.3])
def test_switch_per_het_rate(cohort, tmp_path, p):
    ctx = _ctx(cohort, tmp_path, switch_per_het=p)
    obs = _observed(ctx)
    ch, npairs = _transitions(ctx, obs)
    assert ch == ctx.phase_stats["switch"]          # one transition per switch, none otherwise
    assert abs(ch / npairs - p) < 6 * np.sqrt(p * (1 - p) / npairs)
    # genotypes are unchanged
    assert np.array_equal(obs.sum(axis=1), _truth(ctx).sum(axis=1))


def test_switch_per_mb_depends_on_distance(cohort, tmp_path):
    rate = 20.0
    ctx = _ctx(cohort, tmp_path, switch_per_mb=rate)
    obs = _observed(ctx)
    sw, het = _swap_state(ctx, obs)
    pos = ctx.variants.pos / 1e6
    short = 0
    exp_pairs = 0.0
    for c in ctx.chromosomes():
        s = ctx.variants.slice_of(c)
        for i in range(ctx.n):
            idx = np.flatnonzero(het[i, s])
            d = np.diff(pos[s][idx])
            ch = sw[i, s][idx][1:] != sw[i, s][idx][:-1]
            exp_pairs += (-0.5 * np.expm1(-2.0 * rate * d)).sum()
            short += ch.sum()
    assert abs(short - exp_pairs) < 6 * np.sqrt(exp_pairs)


def test_switch_per_mb_saturates_at_one_half(cohort, tmp_path):
    """Audit batch 5, #8: far apart, the phase of two heterozygous sites is random (an odd
    number of switches has probability 1/2), not almost surely switched."""
    ctx = _ctx(cohort, tmp_path, switch_per_mb=1e5)
    obs = _observed(ctx)
    sw, het = _swap_state(ctx, obs)
    toggles = pairs = 0
    for c in ctx.chromosomes():
        s = ctx.variants.slice_of(c)
        for i in range(ctx.n):
            idx = np.flatnonzero(het[i, s])
            toggles += int((sw[i, s][idx][1:] != sw[i, s][idx][:-1]).sum())
            pairs += max(idx.size - 1, 0)
    assert pairs > 100
    assert abs(toggles / pairs - 0.5) < 6 * np.sqrt(0.25 / pairs)


def test_flip_rate(cohort, tmp_path):
    p = 0.05
    ctx = _ctx(cohort, tmp_path, flip_rate=p)
    obs = _observed(ctx)
    sw, het = _swap_state(ctx, obs)
    n = int(het.sum())
    assert sw.sum() == ctx.phase_stats["flip"]
    assert abs(sw.sum() / n - p) < 6 * np.sqrt(p * (1 - p) / n)


def test_reproducible_and_independent_of_block_size(cohort, tmp_path):
    a = _observed(_ctx(cohort, tmp_path, switch_per_het=0.2, flip_rate=0.05, miss=0.03),
                  block_size=37)
    b = _observed(_ctx(cohort, tmp_path, switch_per_het=0.2, flip_rate=0.05, miss=0.03),
                  block_size=300)
    c = _observed(_ctx(cohort, tmp_path, seed=4, switch_per_het=0.2, flip_rate=0.05, miss=0.03))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_validation():
    with pytest.raises(ValueError):
        PhaseErrors(switch_per_het=0.1, switch_per_mb=1.0)
    with pytest.raises(ValueError):
        PhaseErrors(flip_rate=1.5)
    assert PhaseErrors.from_dict(PhaseErrors(switch_per_mb=2.0).to_dict()).switch_per_mb == 2.0


def test_manifest_records_phase_errors(cohort, tmp_path):
    lay = Layout(name="t", outputs=(Output(writer="sample_list", path="s.txt"),),
                 phase_errors=PhaseErrors(switch_per_het=0.1))
    res = export_cohort(cohort, tmp_path / "r", lay, seed=1)
    m = json.loads((res.truth_root / "export.json").read_text())
    assert m["phase_errors"]["switch_per_het"] == 0.1
    assert m["phase_errors"]["streams"] == ["phase_switch", "phase_flip"]
    res0 = export_cohort(cohort, tmp_path / "r0", lay.replace(phase_errors=PhaseErrors()), seed=1)
    assert "phase_errors" not in json.loads((res0.truth_root / "export.json").read_text())


def _read_pgen(path, m, n):
    pgenlib = pytest.importorskip("pgenlib")
    r = pgenlib.PgenReader(path.encode())
    h = np.empty((m, 2 * n), np.int32)
    ph = np.empty((m, n), np.uint8)
    r.read_alleles_and_phasepresent_range(0, m, h, ph)
    return np.stack([h[:, 0::2], h[:, 1::2]], axis=1)       # (m, 2, n)


def test_phased_pgen_carries_phase_errors(cohort, tmp_path):
    import csv
    outs = (Output(writer="plink2", path="g/chr{chrom}", options={"phased": True}),)
    lay0 = Layout(name="t", outputs=outs)
    lay1 = lay0.replace(phase_errors=PhaseErrors(switch_per_het=0.2))
    r0 = export_cohort(cohort, tmp_path / "a", lay0, seed=5)
    r1 = export_cohort(cohort, tmp_path / "b", lay1, seed=5)
    with open(r0.truth_root / "samples.tsv") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    gi = np.array([int(x["global_index"]) for x in rows])
    with open(r0.truth_root / "variants.tsv") as fh:
        vr = [x for x in csv.DictReader(fh, delimiter="\t") if x["CHROM"] == "1"]
    sites = np.array([int(x["site"]) for x in vr])
    truth = cohort.genotypes.store.haplotypes(gi, cohort.genotypes.sites[sites]).transpose(2, 1, 0)
    h0 = _read_pgen(str(r0.root / "g/chr1.pgen"), len(vr), len(gi))
    h1 = _read_pgen(str(r1.root / "g/chr1.pgen"), len(vr), len(gi))
    assert np.array_equal(h0, truth)                       # rate 0: bit-identical to the truth
    assert not np.array_equal(h1, truth)
    assert np.array_equal(h1.sum(axis=1), truth.sum(axis=1))   # genotypes unchanged
    m = json.loads((r1.truth_root / "export.json").read_text())["phase_errors"]["realized"]
    assert m["switch"] > 0 and m["het"] > 0 and m["flip"] == 0
    assert json.loads((r0.truth_root / "export.json").read_text()).get("phase_errors") is None
