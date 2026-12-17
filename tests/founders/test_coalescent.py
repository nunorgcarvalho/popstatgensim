"""Founders from the long time scale (`founders.Coalescent`, `founders.TreeSequence`): the
tree-sequence founder store, genome-slot site selection, realizations and the recipe cache, and
populations that run, save, reload and compose with them (design note deep_time_design.md, stage
1; D-0141 to D-0151)."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

msprime = pytest.importorskip("msprime")
tskit = pytest.importorskip("tskit")
pytest.importorskip("tszip")

import popstatgensim as psg  # noqa: E402
from helpers.populations import same_population, simple_arch  # noqa: E402
from popstatgensim.core import SpecError  # noqa: E402
from popstatgensim.founders import Coalescent, FounderSpec, TreeSequence  # noqa: E402
from popstatgensim.founders import coalescent as cmod  # noqa: E402
from popstatgensim.founders.sites import (  # noqa: E402
    ARRAY_RULES,
    _spread,
    parse_rule,
    select_sites,
)
from popstatgensim.founders.treeseq import TreeSequenceHaplotypes, tile_width  # noqa: E402
from popstatgensim.io import _json  # noqa: E402
from popstatgensim.io.population import FounderRecipeError  # noqa: E402
from popstatgensim.study.genome import GenomeSpec, Sites  # noqa: E402


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    d = tmp_path / "tscache"
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(d))
    return d


def small(n=60, chromosomes=("a", "b"), length=1e6, **kw):
    """A uniform-map history of one constant-size deme (fast)."""
    return Coalescent(samples={"pop": n}, chromosomes=chromosomes, genetic_map=None,
                      length_bp=length, recombination_rate=1e-8,
                      mutation_rate=kw.pop("mutation_rate", 3e-8), **kw)


def truth(haps: TreeSequenceHaplotypes) -> np.ndarray:
    """(K, M) alleles from tskit's genotype matrix at the founders' sites."""
    parts = []
    for src in haps.chromosomes:
        G = src.get().genotype_matrix(alleles=("0", "1"), samples=haps.samples)
        parts.append(G[src.site_ids])
    return np.concatenate(parts).T.astype(np.uint8)


# -- the store ----------------------------------------------------------------------------------

def test_store_reads_equal_tskit_genotypes():
    mp, f = small().make(Sites(select="sequence"), np.random.default_rng(1))
    h = f.haplotypes
    G = truth(h)
    m = mp.n_sites
    assert G.shape == (h.n_haplotypes, m) and m > 50
    assert np.array_equal(h.block(0, m), G)
    rows = np.array([5, 3, 3, 100, h.n_haplotypes - 1])
    assert np.array_equal(h.block(7, m - 2, rows), G[rows, 7:m - 2])
    sites = np.array([0, m - 1, 13, 13, m // 2])
    assert np.array_equal(h.take(sites), G[:, sites])
    assert np.array_equal(h.take(sites, rows), G[np.ix_(rows, sites)])
    assert np.array_equal(h.allele_freq(), G.mean(axis=0))
    assert np.array_equal(h.allele_freq(sites), G.mean(axis=0)[sites])
    # p0 is the realized frequency in the founders (D-0144)
    assert np.array_equal(f.freq, G.mean(axis=0))
    assert np.array_equal(h.materialize().block(0, m), G)
    assert h.block(3, 3).shape == (h.n_haplotypes, 0)


def test_tiles_cache_and_chromosome_bounds_do_not_change_reads():
    mp, f = small(n=40, chromosomes=("a", "b", "c")).make(Sites(select="sequence"),
                                                           np.random.default_rng(2))
    h = f.haplotypes
    G = truth(h)
    m = mp.n_sites
    for tile, cache, ts_bytes in [(8, 0, 1), (16, 64, 10**9), (24, 10**9, 1), (4096, 10**9, 10**9)]:
        g = TreeSequenceHaplotypes(h.chromosomes, h.samples, h.allele_freq() * h.n_haplotypes,
                                   cache_bytes=cache, ts_bytes=ts_bytes, tile=tile)
        assert g.decode_width == tile
        rows = np.array([1, 0, 77, 30])
        for a, b in [(0, m), (5, 61), (m - 9, m)]:
            assert np.array_equal(g.block(a, b, rows), G[rows, a:b])
        assert np.array_equal(g.take(np.arange(m)[::-3]), G[:, ::-3])
        assert g.cached_bytes <= max(cache, 0) or len(g._cache) == 1
        if ts_bytes == 1:
            assert sum(c.ts is not None for c in g.chromosomes) == 1
    with pytest.raises(ValueError, match="multiple of 8"):
        TreeSequenceHaplotypes(h.chromosomes, h.samples, h.allele_freq() * 80, tile=12)


@pytest.mark.parametrize("n,tile", [(61, 8), (61, 24), (37, 4096)])
def test_tile_decode_is_numpy_packbits(n, tile):
    """The compiled tile decode (per-site packing, then a bit transpose) gives the bits of
    ``np.packbits`` over the haplotype rows, also when the haplotypes are not a multiple of 8
    and a tile ends mid-byte."""
    mp, f = small(n=n, chromosomes=("a", "b")).make(Sites(select="sequence"),
                                                     np.random.default_rng(3))
    h = f.haplotypes
    G = truth(h)
    g = TreeSequenceHaplotypes(h.chromosomes, h.samples, h.allele_freq() * h.n_haplotypes,
                               cache_bytes=0, tile=tile)
    m = mp.n_sites
    for a in range(0, m, tile):
        b = min(m, a + tile)
        assert np.array_equal(g._decode(a, b), np.packbits(G[:, a:b], axis=1))


@pytest.mark.parametrize("processes", [1, 3])
def test_tile_store_holds_the_decoded_tiles(tmp_path, processes):
    """The tile store (opt-in) holds the tiles byte for byte; reads from it equal tskit's
    genotypes; a later store over the same realization, sites and tile width reuses the file."""
    import os

    spec = small(n=61, chromosomes=("a", "b", "c"))
    mp, f = spec.make(Sites(select="sequence"), np.random.default_rng(5))
    h = f.haplotypes
    G = truth(h)
    m = mp.n_sites
    g = TreeSequenceHaplotypes(h.chromosomes, h.samples, h.allele_freq() * h.n_haplotypes,
                               cache_bytes=0, tile=24)
    g.provenance = h.provenance
    d = tmp_path / "tiles"
    path = g.use_tile_store(d, processes=processes)
    assert g.tile_store == path and g.bulk and g.tiles_decoded == g.n_tiles
    assert sorted(x.name for x in d.iterdir()) == sorted([path.name, path.stem + ".json"])
    for t in range(g.n_tiles):
        a = t * 24
        assert np.array_equal(g._tile_bits(t), np.packbits(G[:, a:min(m, a + 24)], axis=1))
    rows = np.array([1, 0, 121, 30, 30])
    assert np.array_equal(g.block(0, m), G)
    assert np.array_equal(g.block(5, m - 3, rows), G[rows, 5:m - 3])
    assert np.array_equal(g.take(np.arange(m)[::-2], rows), G[np.ix_(rows, np.arange(m)[::-2])])
    assert np.array_equal(g.materialize().block(0, m), G)
    # a fresh store of the same realization reuses the file
    mp2, f2 = spec.make(Sites(select="sequence"), np.random.default_rng(5))
    h2 = f2.haplotypes
    h2._tile = 24
    stamp = os.stat(path).st_mtime_ns
    assert h2.use_tile_store(d) == path and h2.tiles_decoded == 0
    assert os.stat(path).st_mtime_ns == stamp
    assert np.array_equal(h2.block(0, m), G)
    # another tile width or another site selection is another file
    assert h.tile_key() != g.tile_key()
    mp3, f3 = spec.make(Sites(select="maf>=0.05"), np.random.default_rng(5))
    assert f3.haplotypes.tile_key() != h.tile_key()


def test_tile_store_lock_and_option(tmp_path, monkeypatch):
    import os
    import time

    from popstatgensim.founders.treeseq import apply_tile_option, tile_store_dir

    mp, f = small(n=40).make(Sites(select="sequence"), np.random.default_rng(6))
    h = f.haplotypes
    d = tmp_path / "t"
    d.mkdir()
    lock = d / f"{h.tile_key()}.lock"
    lock.write_text("gone 1\n")
    old = time.time() - 7200
    os.utime(lock, (old, old))                       # left by a dead job: taken over
    h.use_tile_store(d, processes=1)
    assert not lock.exists()
    with pytest.raises(TimeoutError):                # a live lock and no file: wait, then fail
        g = small(n=40).make(Sites(select="maf>=0.1"), np.random.default_rng(6))[1].haplotypes
        (d / f"{g.tile_key()}.lock").write_text("busy 1\n")
        g.use_tile_store(d, wait=0.5)
    monkeypatch.setenv("POPSTATGENSIM_TILE_CACHE", "off")
    assert tile_store_dir() is None
    with pytest.raises(ValueError, match="no tile store directory"):
        h.use_tile_store()
    monkeypatch.setenv("POPSTATGENSIM_TILE_CACHE", str(tmp_path / "env"))
    apply_tile_option(f, {"processes": 2})
    assert h.tile_store.parent == tmp_path / "env"
    with pytest.raises(ValueError, match="unknown keys"):
        apply_tile_option(f, {"cores": 2})
    eager = small(n=40).make(Sites(select="sequence"), np.random.default_rng(6))[1]
    apply_tile_option(eager, None)
    assert eager.haplotypes.tile_store is None


def test_tile_width_bounds():
    assert tile_width(2) == 4096 and tile_width(65_536) == 4096
    assert tile_width(600_000) == 256 and tile_width(10**8) == 64


# -- site selection ---------------------------------------------------------------------------

def test_parse_rule():
    assert parse_rule("sequence").kind == "sequence"
    r = parse_rule("maf>=0.05")
    assert (r.kind, r.maf, r.label) == ("maf", 0.05, "maf>=0.05")
    assert parse_rule("array").label == "array/1" and parse_rule("array/1").version == 1
    for bad in ("maf>=0", "maf>=0.6", "maf>=x", "array/99", "array/x", "chip"):
        with pytest.raises(ValueError):
            parse_rule(bad)


def test_rules_keep_what_they_say():
    spec = small(n=80)
    mp_s, f_s = spec.make(Sites(select="sequence"), np.random.default_rng(3))
    p = f_s.freq
    assert np.all((p > 0) & (p < 1))
    mp_m, f_m = spec.make(Sites(select="maf>=0.1"), np.random.default_rng(3))
    maf = np.minimum(f_m.freq, 1 - f_m.freq)
    assert np.all(maf >= 0.1 - 1e-12)
    assert mp_m.n_sites == int((np.minimum(p, 1 - p) >= 0.1 - 1e-12).sum())
    # the kept sites are a subset of the sequence sites, at the same positions and cM
    key_s = set(zip(mp_s.chrom.tolist(), mp_s.pos_bp.tolist()))
    assert set(zip(mp_m.chrom.tolist(), mp_m.pos_bp.tolist())) <= key_s
    # explicit positions: chromosome index and bp; unknown positions are dropped and counted
    want_c = np.array([0, 0, 1, 1])
    want_p = np.array([mp_s.pos_bp[3], mp_s.pos_bp[0], mp_s.pos_bp[-1], 17])
    mp_p, f_p = spec.make(Sites(select="positions", chrom=want_c, pos_bp=want_p),
                          np.random.default_rng(3))
    assert mp_p.n_sites == 3
    rep = f_p.haplotypes.provenance["sites"]["per_chromosome"]
    assert rep[1]["missing"] == 1 and rep[0]["missing"] == 0


def test_array_rule_follows_the_spectrum_and_spreads_sites():
    from popstatgensim.founders.spectra import allele_spectrum

    rng = np.random.default_rng(0)
    n_h = 20_000
    S = 200_000
    counts = [rng.integers(1, n_h, size=S)]
    pos = [np.sort(rng.choice(10**8, S, replace=False)).astype(np.float64)]
    sel = select_sites(parse_rule("array"), counts, n_h, pos, [4e7])
    rule = ARRAY_RULES[1]
    target = round(rule["n_sites"] / rule["genome_bp"] * 4e7)
    info = sel.report["per_chromosome"][0]
    assert info["target"] == target
    ids = sel.site_ids[0]
    assert info["kept"] == ids.size == target - info["shortfall"]
    sp = allele_spectrum("ukb_array")
    p = counts[0][ids] / n_h
    maf = np.minimum(p, 1 - p)
    got = np.histogram(maf, sp.edges)[0]
    pa = counts[0] / n_h
    avail = np.histogram(np.minimum(pa, 1 - pa), sp.edges)[0]
    want = np.floor(target * sp.probs)
    assert np.all(got >= np.minimum(want, avail) - 1) and np.all(got <= want + 2)
    assert info["shortfall"] > 0 and got[0] == avail[0]        # the rarest bin cannot be filled
    # deterministic
    again = select_sites(parse_rule("array/1"), counts, n_h, pos, [4e7])
    assert np.array_equal(again.site_ids[0], ids)
    # evenly spread ranks
    r = _spread(1000, 10)
    assert np.array_equal(r, np.arange(50, 1000, 100)) and _spread(5, 9).tolist() == list(range(5))


def test_sites_spec():
    s = Sites()
    assert s.select == "array"                     # provisional default (the user's call)
    assert GenomeSpec.from_dict({"kind": "sites", "select": "maf>=0.01"}) == Sites(select="maf>=0.01")
    with pytest.raises(SpecError):
        Sites(select="positions")
    with pytest.raises(SpecError):
        Sites(select="array", chrom=np.array([0]), pos_bp=np.array([5]))
    with pytest.raises(SpecError):
        Sites(select="nope")
    with pytest.raises(SpecError, match="site selection"):
        s.build()
    with pytest.raises(TypeError, match="site selection"):
        small().make(psg.GenomeMap.uniform(10), np.random.default_rng(0))


def test_map_reads_the_history_s_map():
    spec = small(n=30, chromosomes=("x",), length=2e6)
    mp, f = spec.make(Sites(select="sequence", sex_ratio_fm=1.5, interference_nu=4.0),
                      np.random.default_rng(4))
    assert np.allclose(mp.pos_cm, mp.pos_bp * 1e-8 * 100)
    assert np.allclose(mp.chrom_cm, [2e6 * 1e-8 * 100])
    assert mp.interference_nu == 4.0 and mp.sex_ratio_fm == 1.5
    assert mp.pos_bp.dtype == np.int64 and np.all(np.diff(mp.pos_bp) > 0)


# -- the history ------------------------------------------------------------------------------

def test_spec_validation_and_round_trip():
    s = small(library_size=4, realization=2, handoff_size=500.0, recent_model=None)
    d = json.loads(json.dumps(s.to_dict()))
    assert FounderSpec.from_dict(d) == s
    bad = [dict(samples={}), dict(samples={"a": 1, "b": 1}),
           dict(library_size=2, realization=2), dict(handoff_size=0.0),
           dict(recent_model=("hudson", 10.0)), dict(model_edits={"sizez": {}}),
           dict(chromosomes=("1", "chr1"))]
    for b in bad:
        kw = dict(samples={"pop": 5}, genetic_map=None, length_bp=1e5, recombination_rate=1e-8)
        kw.update(b)
        with pytest.raises(SpecError):
            Coalescent(**kw)
    with pytest.raises(SpecError):                   # a genetic map and a uniform length
        Coalescent(samples={"pop": 5}, length_bp=1e5)
    assert Coalescent(samples={"a": 3, "b": 4}, model="x").n == 7


def test_handoff_size_and_edits_shape_the_demography():
    dem = small(n=50).demography_model()
    assert dem["pop"].initial_size == 50 and dem["pop"].growth_rate == 0
    dem = small(n=50, handoff_size=123.0).demography_model()
    assert dem["pop"].initial_size == 123.0
    graph = {"time_units": "generations",
             "demes": [{"name": "anc", "epochs": [{"start_size": 1000, "end_time": 200}]},
                       {"name": "A", "ancestors": ["anc"], "epochs": [{"start_size": 400}]},
                       {"name": "B", "ancestors": ["anc"], "epochs": [{"start_size": 300}]}]}
    s = Coalescent(samples={"B": 20, "A": 10}, demography=graph, genetic_map=None,
                   length_bp=5e5, recombination_rate=1e-8, handoff_size=900.0,
                   model_edits={"sizes": {"anc": 2000.0}})
    dem = s.demography_model()
    assert dem["A"].initial_size == 900 and dem["B"].initial_size == 900
    assert dem["anc"].initial_size == 2000
    mp, f = s.make(Sites(select="sequence"), np.random.default_rng(0))
    assert f.deme_names == ["B", "A"]
    assert np.bincount(f.deme).tolist() == [20, 10]
    with pytest.raises(ValueError, match="not in the history"):
        Coalescent(samples={"C": 3}, demography=graph, genetic_map=None, length_bp=1e5,
                   recombination_rate=1e-8).demography_model()


def test_realizations_independent_library_and_pinned(_cache):
    spec = small(n=30, chromosomes=("a",))
    _, f1 = spec.make(Sites(select="sequence"), np.random.default_rng(1))
    _, f1b = spec.make(Sites(select="sequence"), np.random.default_rng(1))
    _, f2 = spec.make(Sites(select="sequence"), np.random.default_rng(2))
    p1, p2 = f1.haplotypes.provenance, f2.haplotypes.provenance
    assert p1["realization"]["policy"] == "independent" and p1["realization"]["member"] is None
    assert p1["realization"] == f1b.haplotypes.provenance["realization"]
    assert p1["realization"]["seed"] != p2["realization"]["seed"]
    assert p1["simulated"] == ["a"] and f1b.haplotypes.provenance["simulated"] == []  # cached
    assert np.array_equal(f1.haplotypes.block(0, f1.n_sites), f1b.haplotypes.block(0, f1b.n_sites))
    lib = small(n=30, chromosomes=("a",), library_size=3)
    members = {}
    for seed in range(12):
        _, f = lib.make(Sites(select="sequence"), np.random.default_rng(seed))
        r = f.haplotypes.provenance["realization"]
        assert r["policy"] == "library" and 0 <= r["member"] < 3
        members.setdefault(r["member"], set()).add(r["seed"])
    assert all(len(v) == 1 for v in members.values()) and len(members) > 1
    # a member's seed depends on the history only, not on the replicate policy fields
    pin = small(n=30, chromosomes=("a",), library_size=3, realization=1)
    _, fp = pin.make(Sites(select="sequence"), np.random.default_rng(99))
    assert fp.haplotypes.provenance["realization"]["seed"] == lib.library_seed(1)
    assert small(n=30, chromosomes=("a",), realization=1).library_seed(1) == lib.library_seed(1)
    assert small(n=31, chromosomes=("a",)).library_seed(1) != lib.library_seed(1)


def test_chromosome_seed_does_not_depend_on_the_other_chromosomes():
    one = small(n=30, chromosomes=("b",), realization=0)
    two = small(n=30, chromosomes=("a", "b"), realization=0)
    assert one.library_seed(0) == two.library_seed(0)
    ts1 = one.simulate(77, "b")
    ts2 = two.simulate(77, "b")
    assert ts1.tables.edges == ts2.tables.edges and ts1.tables.sites == ts2.tables.sites
    assert one.recipe(77, "b") == two.recipe(77, "b")      # one cache entry for both


def test_cache_off_and_version_mismatch(monkeypatch, _cache):
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", "off")
    assert cmod.cache_dir() is None
    spec = small(n=20, chromosomes=("a",))
    mp, f = spec.make(Sites(select="sequence"), np.random.default_rng(5))
    assert not _cache.exists()
    G = truth(f.haplotypes)
    assert np.array_equal(f.haplotypes.block(0, mp.n_sites), G)
    real = f.haplotypes.provenance["realization"]
    with pytest.raises(FounderRecipeError, match="not cached"):
        spec.make(Sites(select="sequence"), None, realization=real,
                  versions={"msprime": "0.0.1"})


def test_a_dtwf_hand_off_with_the_whole_population_sampled():
    """The founders are the whole population at the hand-off: every lineage of the last
    generation is a founder, and recent coalescences are many (DTWF)."""
    spec = small(n=50, chromosomes=("a",), recent_model=("dtwf", 20.0))
    mp, f = spec.make(Sites(select="sequence"), np.random.default_rng(6))
    assert f.n == 50 and mp.n_sites > 0


# -- TreeSequence (made elsewhere) ------------------------------------------------------------

def _write_ts(tmp_path, seed, name):
    dem = msprime.Demography()
    dem.add_population(name="north", initial_size=200)
    dem.add_population(name="south", initial_size=200)
    dem.add_population(name="anc", initial_size=400)
    dem.add_population_split(time=100, derived=["north", "south"], ancestral="anc")
    ts = msprime.sim_ancestry({"south": 6, "north": 9}, demography=dem, sequence_length=5e5,
                              recombination_rate=1e-8, random_seed=seed)
    ts = msprime.sim_mutations(ts, rate=5e-8, random_seed=seed,
                               model=msprime.BinaryMutationModel())
    path = tmp_path / name
    ts.dump(path)
    return path, ts


def test_tree_sequence_founders(tmp_path):
    p1, ts1 = _write_ts(tmp_path, 1, "c1.trees")
    p2, ts2 = _write_ts(tmp_path, 2, "c2.trees")
    spec = TreeSequence(paths=(str(p1), str(p2)), recombination_rate=1e-8)
    mp, f = spec.make(Sites(select="sequence"))
    assert f.deme_names == ["south", "north"] and np.bincount(f.deme).tolist() == [6, 9]
    assert np.array_equal(f.haplotypes.block(0, mp.n_sites), truth(f.haplotypes))
    assert mp.n_chrom == 2
    sha = tuple(f.haplotypes.provenance["sha256"].values())
    mp2, _ = TreeSequence(paths=(str(p1), str(p2)), recombination_rate=1e-8, sha256=sha).make(
        Sites(select="sequence"))
    assert np.array_equal(mp2.pos_bp, mp.pos_bp)
    with pytest.raises(FounderRecipeError, match="sha256"):
        TreeSequence(paths=(str(p1), str(p2)), recombination_rate=1e-8,
                     sha256=(sha[1], sha[0])).make(Sites(select="sequence"))
    # a subset of sample nodes as founders
    nodes = np.arange(4, 16)
    mp3, f3 = TreeSequence(paths=(str(p1),), recombination_rate=1e-8, samples=nodes).make(
        Sites(select="sequence"))
    assert f3.n == 6
    G = ts1.genotype_matrix(alleles=("0", "1"))[:, nodes]
    poly = (G.sum(1) > 0) & (G.sum(1) < 12)
    assert np.array_equal(f3.haplotypes.block(0, mp3.n_sites), G[poly].T)


# -- populations ------------------------------------------------------------------------------

def _genotypes(pop):
    return pop.genome.genotypes(np.arange(pop.individuals.n))


@pytest.mark.parametrize("opts", [{}, {"crossover_draw": "keyed"}, {"compose": "eager"},
                                  {"lazy_founders": False}, "tiles"])
def test_population_runs_saves_reloads_and_continues(tmp_path, opts):
    if opts == "tiles":
        opts = {"founder_tiles": {"dir": str(tmp_path / "tiles"), "processes": 2}}
    spec = small(n=60)
    pop = psg.Population(genome={"kind": "sites", "select": "sequence"}, founders=spec,
                         traits=simple_arch(n_causal=40), seed=3, storage_options=opts)
    pop.run(3)
    assert pop.log[0]["founders"]["provenance"]["realization"]["policy"] == "independent"
    G = _genotypes(pop)
    if "founder_tiles" in opts:
        assert pop.founders.haplotypes.tile_store is not None
        plain = psg.Population(genome={"kind": "sites", "select": "sequence"}, founders=spec,
                               traits=simple_arch(n_causal=40), seed=3)
        plain.run(3)
        assert np.array_equal(G, _genotypes(plain))
    path = pop.save(tmp_path / "p")
    ts_files = sorted(x.name for x in (path / "founders_ts").iterdir())
    assert len(ts_files) == 2 and all(n.endswith(".tsz") for n in ts_files)
    assert "haplotypes" not in json.loads((path / "manifest.json").read_text())["arrays"][
        "founders.npz"]
    q = psg.Population.load(path)
    same_population(pop, q)
    assert np.array_equal(G, _genotypes(q))
    assert isinstance(q.founders.haplotypes, TreeSequenceHaplotypes)
    assert isinstance(pop.founders.haplotypes, TreeSequenceHaplotypes) == opts.get(
        "lazy_founders", True)
    pop.run(1)
    q.run(1)
    same_population(pop, q)
    r = psg.Population.from_spec(pop.spec())
    same_population(pop, r)
    assert pop.spec()["genome"]["kind"] == "sites"


def test_reload_without_saved_tree_sequences(tmp_path, _cache):
    pop = psg.Population(genome=Sites(select="maf>=0.02"), founders=small(n=40), seed=8)
    pop.run(2)
    G = _genotypes(pop)
    path = pop.save(tmp_path / "p")
    shutil.rmtree(path / "founders_ts")
    q = psg.Population.load(path)                  # from the cache
    assert np.array_equal(G, _genotypes(q))
    shutil.rmtree(_cache)
    q = psg.Population.load(path)                  # re-simulated: same versions
    assert np.array_equal(G, _genotypes(q))
    # another msprime version: refused, not re-simulated differently
    shutil.rmtree(_cache)
    mf = path / "manifest.json"
    m = json.loads(mf.read_text())
    st = _json.decode(m["state"])
    st["founders"]["recipe"]["provenance"]["versions"] = {"msprime": "0.0.1"}
    m["state"] = _json.encode(st, "state")
    mf.write_text(json.dumps(m))
    with pytest.raises(FounderRecipeError, match="not cached"):
        psg.Population.load(path)


def test_alleles_form_and_redraw(tmp_path):
    pop = psg.Population(genome=Sites(select="sequence"), founders=small(n=40), seed=9,
                         traits=simple_arch(n_causal=20))
    pop.run(2)
    path = pop.save(tmp_path / "a", founders="alleles")
    assert not (path / "founders_ts").exists()
    q = psg.Population.load(path)
    same_population(pop, q)
    assert q.spec()["genome"] == pop.spec()["genome"]
    for opts in ({}, {"crossover_draw": "keyed"}):
        pop = psg.Population(genome=Sites(select="sequence"), founders=small(n=40), seed=9,
                             traits=simple_arch(n_causal=20), storage_options=opts)
        pop.run(2)
        r = pop.redraw_founders(key=1)
        assert r.map.n_sites != pop.map.n_sites or not np.array_equal(r.map.pos_bp, pop.map.pos_bp)
        np.testing.assert_array_equal(r.individuals.mother, pop.individuals.mother)
        # the same crossovers: the founder labels of every segment are the same
        ids = np.arange(pop.individuals.n - 20, pop.individuals.n)
        a = pop.genome.mosaics(ids) if hasattr(pop.genome, "mosaics") else None
        if a is not None:
            b = r.genome.mosaics(ids)
            assert np.array_equal(a.founder, b.founder) and np.array_equal(a.left, b.left)
    pm = psg.Population(genome=Sites(select="sequence"), founders=small(n=40), seed=9,
                        mutation_rate=1e-4)
    pm.run(1)
    with pytest.raises(SpecError, match="mutation"):
        pm.redraw_founders(key=1)


def test_population_with_a_genetic_map_and_model():
    """stdpopsim's model and genetic map (cached locally), tiny sample on chromosome 21's
    first megabases is not possible with stdpopsim's whole-chromosome maps, so only the map
    reading is checked here: cM positions come from the same map the history used."""
    stdpopsim = pytest.importorskip("stdpopsim")
    spec = Coalescent(samples={"Bronze": 5}, model="AncientEurope_4A21", chromosomes=("chr21",))
    try:
        rm = spec.rate_map("chr21")
    except Exception as e:       # the map is downloaded on first use
        pytest.skip(f"genetic map not available: {e}")
    assert rm.total_mass > 0.5
    dem = spec.demography_model()
    assert dem["Bronze"].initial_size == 5 and dem["Bronze"].growth_rate == 0
    assert spec._mutation_rate() == stdpopsim.get_species("HomSap").get_demographic_model(
        "AncientEurope_4A21").mutation_rate
    assert cmod._rate_map_cm(rm, [rm.sequence_length])[0] == pytest.approx(100 * rm.total_mass)


# -- profiles ---------------------------------------------------------------------------------

def test_profile_families_take_coalescent_founders():
    from popstatgensim import profiles

    co = {"genetic_map": None, "length_bp": 5e5, "recombination_rate": 1e-8,
          "chromosomes": ["a"], "mutation_rate": 3e-8, "handoff_ratio": 2.0}
    p = profiles.population("random_mating", founders="coalescent", coalescent=co, generations=2)
    spec = p.spec(40, seed=1, genome={"kind": "sites", "select": "sequence"})
    f = spec.founders
    assert isinstance(f, Coalescent) and f.samples == {"pop": 40} and f.handoff_size == 80.0
    pop = p.build(40, seed=1, genome={"kind": "sites", "select": "sequence"})
    assert pop.individuals.n_generations == 3 and pop.map.n_sites > 0
    with pytest.raises(Exception, match="site selection"):
        p.build(40, seed=1)                              # the default genome slot is a map
    with pytest.raises(Exception, match="founders that supply the map"):
        profiles.population("random_mating", generations=1).build(
            20, seed=1, genome={"kind": "sites"})
    uk = profiles.population("uk_1900_1970@1")
    assert uk.family.slot_aspect("genome", "map_length", {"kind": "sites"}) is None


def test_tile_store_is_the_default_for_many_founders(tmp_path, monkeypatch):
    """Unset founder_tiles turns the tile store on from TILE_STORE_MIN_FOUNDERS founders (with a
    default directory), not below it, and never with False; the alleles are the same."""
    from popstatgensim.founders import treeseq as T

    spec = small(n=60)
    kw = dict(genome={"kind": "sites", "select": "sequence"}, founders=spec,
              traits=simple_arch(n_causal=40), seed=3)
    below = psg.Population(**kw)
    assert below.founders.haplotypes.tile_store is None
    monkeypatch.setattr(T, "TILE_STORE_MIN_FOUNDERS", 50)
    monkeypatch.setenv("POPSTATGENSIM_TILE_CACHE", str(tmp_path / "tiles"))
    above = psg.Population(**kw)
    assert above.founders.haplotypes.tile_store is not None
    off = psg.Population(**kw, storage_options={"founder_tiles": False})
    assert off.founders.haplotypes.tile_store is None
    monkeypatch.setenv("POPSTATGENSIM_TILE_CACHE", "off")
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", "")
    nodir = psg.Population(**kw)
    assert nodir.founders.haplotypes.tile_store is None
    for p in (above, off, nodir):
        p.run(2)
    below.run(2)
    G = _genotypes(below)
    for p in (above, off, nodir):
        assert np.array_equal(G, _genotypes(p))


# -- Phase 0 exact efficiency tests (PSGS-E1, E2, E3) -----------------------------------------

def test_sparse_take_direct_equals_tiled_without_decoding_tiles():
    """PSGS-E1: sparse `take` (< 25% of tile width, uncached, no disk tile store) decodes
    requested sites directly via `tskit.Variant.decode` without decoding full tiles."""
    mp, f = small(n=50, chromosomes=("a", "b", "c"), length=2e6).make(
        Sites(select="sequence"), np.random.default_rng(11))
    h = f.haplotypes
    G = truth(h)
    m = mp.n_sites
    assert m >= 128
    g = TreeSequenceHaplotypes(h.chromosomes, h.samples, h.allele_freq() * h.n_haplotypes,
                               cache_bytes=10**9, ts_bytes=10**9, tile=128)
    # 5 sites across multiple tiles (unordered + repeated) -> well below 25% of tile=128
    sparse = np.array([m - 1, 0, 5, 5, m // 2, 13])
    rows = np.array([10, 0, 99, 10])
    assert np.array_equal(g.take(sparse), G[:, sparse])
    assert np.array_equal(g.take(sparse, rows), G[np.ix_(rows, sparse)])
    assert g.tiles_decoded == 0
    # Dense request in tile 0 (>= 25% of 128 = 32 sites) decodes and caches tile 0
    dense = np.arange(0, 40)
    assert np.array_equal(g.take(dense, rows), G[np.ix_(rows, dense)])
    assert g.tiles_decoded == 1
    # Subsequent sparse read in already-cached tile 0 uses the cache without extra tile decodes
    assert np.array_equal(g.take(np.array([1, 2]), rows), G[np.ix_(rows, [1, 2])])
    assert g.tiles_decoded == 1


def test_ts_fingerprint_fast_head_and_legacy_roundtrip(tmp_path):
    """PSGS-E2: tree-sequence recipe fingerprint probes only the head without decoding full
    tiles, round-trips across lazy_founders=False/True, and stays backward-compatible with
    manifests lacking `fingerprint_scope`."""
    from popstatgensim.io.population import _fingerprint

    spec = small(n=40, chromosomes=("a", "b", "c"), length=2e6)
    pop = psg.Population(genome=Sites(select="sequence"), founders=spec, seed=13)
    pop.run(1)
    assert pop.founders.haplotypes.tiles_decoded == 0
    path = pop.save(tmp_path / "fast")
    # Fingerprint on save decoded zero full tiles (32 < 25% of tile=4096)
    assert pop.founders.haplotypes.tiles_decoded == 0
    mf = json.loads((path / "manifest.json").read_text())
    st = _json.decode(mf["state"])
    assert st["founders"]["recipe"]["fingerprint_scope"] == "head"
    q = psg.Population.load(path)
    assert q.founders.haplotypes.tiles_decoded == 0
    same_population(pop, q)
    # Round-trip when saved with lazy_founders=False (materialized FounderHaplotypes)
    eager = psg.Population(genome=Sites(select="sequence"), founders=spec, seed=13,
                           storage_options={"lazy_founders": False})
    eager.run(1)
    p_eager = eager.save(tmp_path / "eager")
    same_population(eager, psg.Population.load(p_eager))
    # Backward compatibility: old manifest without fingerprint_scope (full-genome fingerprint)
    st["founders"]["recipe"].pop("fingerprint_scope")
    st["founders"]["recipe"]["fingerprint"] = _fingerprint(pop.founders.haplotypes)
    mf["state"] = _json.encode(st, "state")
    (path / "manifest.json").write_text(json.dumps(mf))
    same_population(pop, psg.Population.load(path))


def test_meta_npz_sidecar_skips_tsz_decompression_and_contiguous_tile_chunks(_cache, monkeypatch):
    """PSGS-E3: `{digest}.meta.npz` sidecar skips `.tsz` decompression on cache hit and matches
    exact map/counts/demes; `site_counts` fast path matches subset path; tile workers receive
    contiguous tile ranges."""
    from popstatgensim.founders.treeseq import site_counts

    spec = small(n=40, chromosomes=("a", "b", "c"))
    mp1, f1 = spec.make(Sites(select="sequence"), np.random.default_rng(21))
    meta_files = list(_cache.glob("*.meta.npz"))
    assert len(meta_files) == 3
    # Verify site_counts fast path (all samples) equals subset/permuted path
    ts0 = f1.haplotypes.chromosomes[0].get()
    all_s = ts0.samples()
    assert np.array_equal(site_counts(ts0, all_s), site_counts(ts0, all_s[::-1]))
    # On cache hit, Coalescent.make must NOT decompress any .tsz file
    monkeypatch.setattr(cmod, "_load_ts", lambda p: (_ for _ in ()).throw(
        AssertionError(f"unexpected .tsz load: {p}")))
    mp2, f2 = spec.make(Sites(select="sequence"), np.random.default_rng(21))
    assert np.array_equal(mp1.chrom, mp2.chrom)
    assert np.array_equal(mp1.pos_bp, mp2.pos_bp)
    assert np.array_equal(mp1.pos_cm, mp2.pos_cm)
    assert np.array_equal(mp1.chrom_cm, mp2.chrom_cm)
    assert np.array_equal(f1.deme, f2.deme)
    assert f1.deme_names == f2.deme_names
    assert np.array_equal(f1.freq, f2.freq)
    assert all(c.ts is None for c in f2.haplotypes.chromosomes)
    # Contiguous tile assignment formula covers 0..T-1 without gaps or overlap
    for T, P in [(10, 3), (100, 7), (4, 4), (17, 5)]:
        ranges = [list(range((w * T) // P, ((w + 1) * T) // P)) for w in range(P)]
        assert all(r == list(range(r[0], r[-1] + 1)) for r in ranges)
        assert [t for r in ranges for t in r] == list(range(T))
