"""Founders container, specs, Independent, FromArrays, Coalescent and block-wise assembly."""

import numpy as np
import pytest

from popstatgensim.core import OptionalDependencyError, SpecError
from popstatgensim.founders import (
    Coalescent,
    TreeSequence,
    Copying,
    Founders,
    FounderSpec,
    FromArrays,
    Independent,
    Node,
    Structured,
)
from popstatgensim.founders import base as base_mod
from popstatgensim.genome import FounderHaplotypes, GenomeMap

ALL_SPECS = [
    Independent(n=5),
    Independent(n=5, afs=("beta", 0.5, 0.5)),
    Independent(n=5, afs=("neutral", 0.01)),
    Independent(n=5, afs=np.linspace(0.1, 0.9, 40)),
    Structured.islands(3, 4, 0.1),
    Structured.grid(3, 5, 2, [0.05, 0.02, 0.01]),
    Structured.islands(2, 3, 0.2, admixture=np.array([[0.25, 0.75], [1.0, 0.0]])),
    Structured.islands(2, 0, 0.2, admixture=("dirichlet", 1.0, 2.0), n_admixed=6),
    Structured(tree=Node(fst=0.01, children=(Node(name="a", fst=0.1, n=3),
                                             Node(fst=0.05, children=(Node(n=2), Node(n=4)))))),
    Copying(base=Structured.islands(2, 4, 0.1), panel_size=4, rate_variation=0.5),
    FromArrays(haplotypes=np.eye(4, 40, dtype=np.uint8), deme=np.array([1, 0]),
               deme_names=("a", "b")),
    Coalescent(samples={"pop": 10}, genetic_map=None, length_bp=1e5, recombination_rate=1e-8),
    TreeSequence(paths=("chr1.trees",), recombination_rate=1e-8),
]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: type(s).__name__)
def test_specs_round_trip(spec):
    d = spec.to_dict()
    assert FounderSpec.from_dict(d) == spec
    assert type(spec).from_dict(d) == spec
    import json
    assert FounderSpec.from_dict(json.loads(json.dumps(d))) == spec


@pytest.mark.parametrize("spec", ALL_SPECS[:-2], ids=lambda s: type(s).__name__)
def test_generate_shapes_and_determinism(spec):
    m = GenomeMap.uniform(40, n_chrom=2)
    f = spec.generate(m, np.random.default_rng(3))
    assert isinstance(f, Founders)
    assert f.haplotypes.n_haplotypes == 2 * f.n and f.n_sites == 40
    assert f.deme.dtype == np.int32 and f.deme.shape == (f.n,)
    assert np.all(np.diff(f.deme) >= 0) or isinstance(spec, FromArrays)
    h = f.haplotypes.block(0, 40)
    assert np.array_equal(f.realized_freq(), h.mean(axis=0))
    assert np.array_equal(f.realized_freq([3, 0, 3]), h.mean(axis=0)[[3, 0, 3]])
    if isinstance(spec, FromArrays):
        # given genotypes have no model: p0 is the realized frequency (decision D-0101)
        assert np.array_equal(f.freq, h.mean(axis=0))
    else:
        # freq (p0) is the model's root (ancestral) frequency from afs, not a count (D-0099,
        # D-0101); a Copying spec takes its base's, from which its panels are drawn
        model = spec.base if isinstance(spec, Copying) else spec
        assert np.array_equal(f.freq, model.root_freq(40, np.random.default_rng(3)))
    g = spec.generate(m, np.random.default_rng(3), packed=True)
    assert g.haplotypes.packed
    assert np.array_equal(g.haplotypes.block(0, 40), h)
    assert np.array_equal(g.freq, f.freq) and np.array_equal(g.deme, f.deme)


def test_founders_validation():
    h = FounderHaplotypes(np.zeros((4, 3), np.uint8))
    f = Founders(h, [0, 1], ["a", "b"], np.zeros(3), {"x": [1.0, 2.0]}, {"s": [1, 2, 3]})
    assert f.n == 2 and f.n_demes == 2 and f.deme.dtype == np.int32
    with pytest.raises(ValueError, match="even"):
        Founders(FounderHaplotypes(np.zeros((3, 3), np.uint8)), [0], ["a"], np.zeros(3))
    with pytest.raises(ValueError, match="deme_names"):
        Founders(h, [0, 2], ["a", "b"], np.zeros(3))
    with pytest.raises(ValueError, match="freq"):
        Founders(h, [0, 0], ["a"], np.zeros(4))
    with pytest.raises(ValueError, match="attrs"):
        Founders(h, [0, 0], ["a"], np.zeros(3), {"x": [1.0]})
    with pytest.raises(ValueError, match="site_attrs"):
        Founders(h, [0, 0], ["a"], np.zeros(3), site_attrs={"s": [1.0]})


def test_deme_freq():
    a = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 1], [0, 1, 1]], np.uint8)
    f = Founders(FounderHaplotypes(a), [0, 2], ["a", "b", "c"], a.mean(axis=0))
    fr = f.deme_freq()
    assert np.allclose(fr[0], [1, 0.5, 0.5]) and np.allclose(fr[2], [0, 0.5, 1])
    assert np.all(np.isnan(fr[1]))
    assert np.allclose(f.deme_freq(np.array([2, 0])), fr[:, [2, 0]], equal_nan=True)


def test_spec_validation_messages():
    with pytest.raises(SpecError, match="afs"):
        Independent(n=3, afs=("gamma", 1.0, 2.0))
    with pytest.raises(SpecError, match="lo <= hi"):
        Independent(n=3, afs=("uniform", 0.6, 0.4))
    with pytest.raises(SpecError, match="n must be"):
        Independent(n=0)
    with pytest.raises(SpecError, match="fst"):
        Node(fst=1.0)
    with pytest.raises(SpecError, match="internal nodes"):
        Node(n=3, children=(Node(n=1),))
    with pytest.raises(SpecError, match="permutation"):
        Structured(tree=Node(children=(Node(n=1, deme=0), Node(n=1, deme=0))))
    with pytest.raises(SpecError, match="no founders"):
        Structured(tree=Node(children=(Node(), Node())))
    with pytest.raises(SpecError, match="n_admixed"):
        Structured.islands(2, 3, 0.1, admixture=("dirichlet", 1.0))
    with pytest.raises(SpecError, match="sum to 1"):
        Structured.islands(2, 3, 0.1, admixture=np.array([[0.5, 0.6]]))
    with pytest.raises(SpecError, match="frequency model"):
        Copying(base=FromArrays(haplotypes=np.zeros((2, 3), np.uint8)))
    with pytest.raises(SpecError, match="panel_size"):
        Copying(base=Independent(n=3), panel_size=1)
    with pytest.raises(ValueError, match="explicit afs"):
        Independent(n=2, afs=np.full(5, 0.5)).generate(GenomeMap.uniform(6),
                                                       np.random.default_rng(0))


def test_independent_frequencies():
    m = GenomeMap.unlinked_sites(5000)
    f = Independent(n=200, afs=("uniform", 0.3, 0.3)).generate(m, np.random.default_rng(0))
    # every allele is Bernoulli(0.3): the pooled frequency is Binomial(400, 0.3) / 400 per site
    assert np.all(f.freq == 0.3)                       # p0 is the latent frequency (D-0099)
    r = f.realized_freq()
    se = np.sqrt(0.3 * 0.7 / 400 / m.n_sites)
    assert abs(r.mean() - 0.3) < 6 * se
    assert abs(r.var() / (0.3 * 0.7 / 400) - 1) < 0.15
    p = np.random.default_rng(1).uniform(0, 1, 5000)
    p[:10], p[10:20] = 0.0, 1.0
    f = Independent(n=50, afs=p).generate(m, np.random.default_rng(2))
    assert np.array_equal(f.freq, p)
    r = f.realized_freq()
    assert np.all(r[:10] == 0) and np.all(r[10:20] == 1)
    assert abs(np.mean(r - p)) < 6 * np.sqrt(np.mean(p * (1 - p)) / 100 / 5000)


def test_afs_spectra():
    rng = np.random.default_rng(0)
    x = base_mod.draw_afs(("neutral", 0.05), 0, 200_000, rng)
    assert x.min() >= 0.05 and x.max() <= 0.95
    # density proportional to 1/x: P(x < t) = log(t / a) / log((1 - a) / a)
    a, t = 0.05, 0.2
    assert abs((x < t).mean() - np.log(t / a) / np.log((1 - a) / a)) < 0.01
    b = base_mod.draw_afs(("beta", 2.0, 6.0), 0, 200_000, rng)
    assert abs(b.mean() - 0.25) < 0.003
    u = base_mod.draw_afs(("uniform", 0.05, 0.95), 0, 200_000, rng)
    assert u.min() >= 0.05 and u.max() <= 0.95 and abs(u.mean() - 0.5) < 0.003


def test_leaf_frequencies_do_not_depend_on_founder_count(monkeypatch):
    m = GenomeMap.unlinked_sites(9000)
    a = Structured.islands(3, 2, 0.1).leaf_freq(m.n_sites, np.random.default_rng(5))
    b = Structured.islands(3, 50, 0.1).leaf_freq(m.n_sites, np.random.default_rng(5))
    assert a.shape == (3, 9000) and np.array_equal(a, b)
    # small allele blocks: many blocks per frequency chunk, still exact bookkeeping
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 64 * 8 * 8)
    assert base_mod._block_width(100) == 8
    f = Structured.islands(3, 50, 0.1).generate(m, np.random.default_rng(5), packed=True)
    assert np.array_equal(f.realized_freq(), f.haplotypes.allele_freq())
    root = Structured.islands(3, 50, 0.1).root_freq(m.n_sites, np.random.default_rng(5))
    assert np.array_equal(f.freq, root)                 # p0 is the root frequency (D-0101)
    assert abs((b.mean(axis=0) - root).mean()) < 0.01   # the leaves drift around it
    fr = f.deme_freq()
    assert np.abs(fr - b).max() < 0.5 and abs((fr - b).mean()) < 0.01


def test_from_arrays():
    h = np.random.default_rng(0).integers(0, 2, (6, 17), dtype=np.uint8)
    f = FromArrays(haplotypes=h, deme=np.array([0, 1, 1])).generate(GenomeMap.uniform(17))
    assert np.array_equal(f.haplotypes.block(0, 17), h)
    assert f.deme_names == ["deme0", "deme1"] and np.array_equal(f.freq, h.mean(axis=0))
    with pytest.raises(ValueError, match="sites"):
        FromArrays(haplotypes=h).generate(GenomeMap.uniform(16))
    with pytest.raises(SpecError):
        FromArrays(haplotypes=h[:5])


def test_tree_sequence_specs_supply_their_map():
    """Coalescent and TreeSequence make their own map (`FounderSpec.make`); `generate` on a
    given map is refused, and every other spec's `make` returns the map it is given."""
    for spec in ALL_SPECS[-2:]:
        assert spec.supplies_map
        with pytest.raises(TypeError, match="supplies its own map"):
            spec.generate(GenomeMap.uniform(10), np.random.default_rng(0))
    m = GenomeMap.uniform(40, n_chrom=2)
    for spec in ALL_SPECS[:-2]:
        assert not spec.supplies_map
        mp, f = spec.make(m, np.random.default_rng(3))
        assert mp is m
        g = spec.generate(m, np.random.default_rng(3))
        assert np.array_equal(f.haplotypes.block(0, 40), g.haplotypes.block(0, 40))
        with pytest.raises(TypeError, match="fills a given map"):
            spec.make({"kind": "sites"}, np.random.default_rng(3))


def test_bernoulli_thresholds_are_exact_at_the_ends():
    p = np.array([[0.0, 1.0, 0.5]])
    out = base_mod._draw_block(np.random.default_rng(0), p, 2000, [(0, 2000, 0)])
    assert np.all(out[:, 0] == 0) and np.all(out[:, 1] == 1)
    assert abs(out[:, 2].mean() - 0.5) < 0.05
