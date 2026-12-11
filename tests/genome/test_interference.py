"""Crossover interference: the gamma-renewal meiosis of `GenomeMap.interference_nu` (D-0145)."""

import hashlib

import numpy as np
import pytest
from helpers.genome_reference import strand_at_fast

import popstatgensim as psg
from popstatgensim.genome import GenomeMap, draw_transmission, recombination_fraction
from popstatgensim.genome.store import mean_adjacent_recombination
from popstatgensim.genome.transmission import draw_site_strands, strand_bits_of

Z = 6.0


def _haldane_digest() -> str:
    h = hashlib.sha256()
    m = GenomeMap.human_like(3000, 22)
    maps = [m, GenomeMap.uniform(500, 3, 2.0), m.with_sex_ratio(1.6),
            m.with_sex_ratios(np.random.default_rng(5).uniform(0.5, 2.5, m.n_sites)),
            GenomeMap.uniform(40, 2, 60.0)]
    for i, mp in enumerate(maps):
        t = draw_transmission(mp, 3001, np.random.default_rng(i))
        for a in (t.start, t.offsets, t.switches):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(draw_site_strands(mp, 777, np.random.default_rng(i + 10)).strand_bits.tobytes())
    return h.hexdigest()


def test_haldane_draws_unchanged():
    # computed with the code before interference existed (integration 850805a)
    assert _haldane_digest() == "1954958d614979d3010f57b54a7ba5ee82fa0324192424f6da53169af6e3b26a"


def test_off_is_the_plain_map():
    m = GenomeMap.human_like(500, 22)
    assert m.interference_nu is None
    assert m.with_interference(None) is m
    on = m.with_interference(4)
    assert on.with_interference(None) == m
    a = draw_transmission(m, 200, np.random.default_rng(1))
    b = draw_transmission(on.with_interference(None), 200, np.random.default_rng(1))
    assert a == b
    assert draw_transmission(on, 200, np.random.default_rng(1)) != a


def test_map_value_semantics():
    m = GenomeMap.human_like(400, 22).with_interference(4)
    assert m.interference_nu == 4.0 and "nu=4" in repr(m)
    assert m != GenomeMap.human_like(400, 22)
    assert GenomeMap.from_dict(m.to_dict()) == m
    assert m.to_dict() == {"kind": "human_like", "n_sites": 400, "n_chrom": 22,
                           "interference_nu": 4.0}
    assert "interference_nu" not in GenomeMap.human_like(400, 22).to_dict()
    # kept by the derived maps
    assert m.subset(slice(0, 100)).interference_nu == 4.0
    assert m.with_sex_ratio(1.6).interference_nu == 4.0
    assert m.with_sex_ratio(1.6).sex_averaged().interference_nu == 4.0
    s = m.with_sex_ratios(np.full(m.n_sites, 2.0))
    assert s.interference_nu == 4.0 and GenomeMap.from_dict(s.to_dict()) == s
    a = GenomeMap(m.chrom, m.pos_bp, m.pos_cm, m.chrom_cm, interference_nu=2.5)
    assert GenomeMap.from_dict(a.to_dict()) == a
    with pytest.raises(ValueError):
        GenomeMap.unlinked_sites(10).with_interference(4)
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            m.with_interference(bad)


def test_map_function():
    d = np.array([0.0, 0.01, 0.1, 0.5, 1.0, 3.0])
    assert np.allclose(recombination_fraction(d), -np.expm1(-2 * d) / 2)
    assert np.allclose(recombination_fraction(d, 1.0), recombination_fraction(d))
    # chi-square model (Zhao, Speed, McPeek 1995), nu = m + 1:
    # r = 1/2 [1 - exp(-2 nu d) sum_{k=0}^{m} (1 - k / nu) (2 nu d)^k / k!]
    for m in (1, 3, 6):
        nu = m + 1
        x = 2 * nu * d
        s = sum((1 - k / nu) * x ** k / np.prod(np.arange(1, k + 1)) for k in range(m + 1))
        assert np.allclose(recombination_fraction(d, float(nu)), 0.5 * (1 - np.exp(-x) * s))
    r4 = recombination_fraction(d, 4.0)
    assert np.all(np.diff(r4) > 0) and r4[0] == 0 and abs(r4[-1] - 0.5) < 1e-6
    assert np.allclose(np.gradient(recombination_fraction(np.linspace(0, 1e-4, 3), 4.0),
                                   np.linspace(0, 1e-4, 3))[0], 1.0, atol=1e-3)   # r'(0) = 1


@pytest.mark.parametrize("nu", [1.0, 2.0, 4.0, 2.5])
def test_recombination_fraction_matches_map_function(nu):
    d = np.array([0.0, 0.02, 0.1, 0.25, 0.5, 1.0, 2.0])
    m = GenomeMap.from_arrays(np.zeros(d.size, dtype=np.int32), np.arange(1, d.size + 1),
                              100 * d, chrom_cm=np.array([250.0])).with_interference(nu)
    g = 200_000
    t = draw_transmission(m, g, np.random.default_rng(21))
    st = strand_at_fast(t, m.ticks)
    rec = (st[:, 1:] != st[:, :1]).mean(axis=0)
    r = recombination_fraction(d[1:], nu)
    se = np.sqrt(r * (1 - r) / g)
    assert np.all(np.abs(rec - r) < Z * se)
    # and adjacent intervals: interference lowers double recombinants below independence
    if nu > 1:
        a, b = st[:, 1] != st[:, 0], st[:, 2] != st[:, 1]
        assert (a & b).mean() < a.mean() * b.mean()


def test_counts_mean_is_the_map_length_and_less_variable():
    m = GenomeMap.human_like(500, 22).with_interference(4)
    g = 40_000
    t = draw_transmission(m, g, np.random.default_rng(3))
    on_boundary = np.isin(t.switches, m.chrom_ticks[1:-1])
    inner = t.switches[~on_boundary]
    gam = np.repeat(np.arange(g), t.n_switches)[~on_boundary]
    chrom = np.searchsorted(m.chrom_ticks, inner, side="right") - 1
    n = np.zeros((g, m.n_chrom))
    np.add.at(n, (gam, chrom), 1)
    lam = m.chrom_cm / 100
    assert np.all(np.abs(n.mean(axis=0) - lam) < Z * np.sqrt(lam / g))
    assert np.all(n.var(axis=0) < 0.85 * lam)              # Poisson would give var = mean


def test_sex_specific_maps():
    base = GenomeMap.uniform(300, n_chrom=3, morgans=3.0)
    ratio = np.where(base.pos_cm < 50, 3.0, 1 / 3)
    m = base.with_sex_ratios(ratio).with_interference(4)
    g = 60_000
    for sex in (0, 1):
        t = draw_transmission(m, g, np.random.default_rng(30 + sex),
                              parent_sex=np.full(g, sex, dtype=np.int8))
        # the strand at a few sites of chromosome 0 against the sex's own map distance
        sites = np.array([0, 20, 50, 80, 99])
        st = strand_at_fast(t, m.ticks[sites])
        pos = m.sex_map(sex)[0][sites] / 100
        rec = (st[:, 1:] != st[:, :1]).mean(axis=0)
        r = recombination_fraction(pos[1:] - pos[0], 4.0)
        assert np.all(np.abs(rec - r) < Z * np.sqrt(r * (1 - r) / g))
        # mean crossovers per meiosis: the sex's map length
        inner = ~np.isin(t.switches, m.chrom_ticks[1:-1])
        assert abs(inner.sum() / g - m.sex_morgans(sex)) < Z * np.sqrt(m.sex_morgans(sex) / g)
    # proportional maps take the shortcut
    p = base.with_sex_ratio(1.6).with_interference(4)
    t = draw_transmission(p, g, np.random.default_rng(5), parent_sex=np.zeros(g, dtype=np.int8))
    assert abs(t.n_switches.mean() - p.sex_morgans(0) - 2 * 0.5) < Z * np.sqrt(4.0 / g)


def test_site_strands_are_the_same_meioses():
    for m in (GenomeMap.human_like(800, 22).with_interference(4),
              GenomeMap.uniform(40, 2, 60.0).with_interference(3),
              GenomeMap.uniform(300, 3, 3.0).with_sex_ratios(np.linspace(0.5, 2, 300))
              .with_interference(4)):
        t = draw_transmission(m, 500, np.random.default_rng(7))
        b = draw_site_strands(m, 500, np.random.default_rng(7))
        assert b == strand_bits_of(t, m)


def test_chunks_and_blocks_do_not_change_the_draws(monkeypatch):
    from popstatgensim.genome import transmission as tmod

    m = GenomeMap.human_like(300, 22).with_interference(4)
    ref = draw_transmission(m, 1000, np.random.default_rng(8))
    monkeypatch.setattr(tmod, "UNIFORM_BLOCK", 50)
    assert draw_transmission(m, 1000, np.random.default_rng(8)) == ref


def test_store_resolution_uses_the_map_function():
    m = GenomeMap.uniform(100, 1, 20.0)
    assert mean_adjacent_recombination(m.with_interference(4)) > mean_adjacent_recombination(m)


def test_population_carries_interference_and_saves_it(tmp_path):
    m = GenomeMap.human_like(300, 22).with_interference(4)
    pop = psg.Population(genome=m, founders=psg.founders.Independent(n=60), seed=2).run(2)
    assert pop.map.interference_nu == 4.0
    q = psg.Population.load(pop.save(tmp_path / "pop"))
    assert q.map == m
    a = GenomeMap(m.chrom, m.pos_bp, m.pos_cm, m.chrom_cm, interference_nu=4)   # arrays form
    pop = psg.Population(genome=a, founders=psg.founders.Independent(n=60), seed=2).run(1)
    q = psg.Population.load(pop.save(tmp_path / "pop2"))
    assert q.map.interference_nu == 4.0
    pop.run(1)
    q.run(1)
    rows = pop.individuals.generation_slice(2)
    assert np.array_equal(pop.genome.haplotypes(rows), q.genome.haplotypes(rows))


def test_genome_spec():
    from popstatgensim.study.genome import GenomeSpec

    s = GenomeSpec.from_dict({"kind": "human_like", "n_sites": 300, "interference_nu": 4})
    assert s.build().interference_nu == 4.0
    plain = GenomeSpec.from_dict({"kind": "human_like", "n_sites": 300})
    assert "interference_nu" not in plain.to_dict()
    assert GenomeSpec.of(s.build()).build() == s.build()
