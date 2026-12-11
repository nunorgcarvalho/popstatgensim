"""Population.save / Population.load: explicit arrays and JSON, indistinguishable after loading."""

from __future__ import annotations

import json
import os
import re
import warnings
import zipfile

import numpy as np
import pytest
from helpers.populations import rich_arch, same_population, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.core.errors import SpecError
from popstatgensim.io import _json, read_manifest
from popstatgensim.io.population import FORMAT_VERSION


def _log_text(pop, timing: bool = True) -> str:
    s = _json.dumps(pop.log)
    return s if timing else re.sub(r'"timing": \{[^}]*\}', "", s)


def _same(a, b, timing: bool = True) -> None:
    """Indistinguishable: tables, values, genotypes, log, spec, store bookkeeping."""
    same_population(a, b)
    assert _log_text(a, timing) == _log_text(b, timing)
    assert a.seed == b.seed and a.storage == b.storage and a.storage_options == b.storage_options
    assert a.keep_genotypes == b.keep_genotypes
    assert set(vars(a)) == set(vars(b))       # no orchestrator state left behind
    assert a.schedule == b.schedule and a.added_traits == b.added_traits
    assert a.mating.to_dict() == b.mating.to_dict()
    assert (a.structure is None) == (b.structure is None)
    if a.structure is not None:
        assert a.structure.to_dict() == b.structure.to_dict()
    assert a.map == b.map and a.map.to_dict() == b.map.to_dict()
    np.testing.assert_array_equal(a.p0, b.p0)
    assert a.genome.generation_slices == b.genome.generation_slices
    for g in range(a.n_generations):
        rows = a.individuals.generation_slice(g)
        assert a.genome.has_genotypes(rows) == b.genome.has_genotypes(rows)
        assert np.array_equal(a.coords(g), b.coords(g)) if a.coords(g) is not None else b.coords(g) is None
    ra, rb = a.architecture, b.architecture
    assert ra.spec.to_dict() == rb.spec.to_dict()
    assert ra.genetic_labels == rb.genetic_labels
    for lab in ra.genetic_labels:
        for x, y in zip(ra.effects(lab), rb.effects(lab)):
            np.testing.assert_array_equal(x, y)
    assert _json.dumps(ra.frozen) == _json.dumps(rb.frozen)
    assert _json.dumps(ra.diagnostics) == _json.dumps(rb.diagnostics)
    sa, sb = ra.state(), rb.state()
    assert sa["label_draws"] == sb["label_draws"]
    assert set(sa["fields"]) == set(sb["fields"])
    for lab in sa["fields"]:
        for k in sa["fields"][lab]:
            np.testing.assert_array_equal(sa["fields"][lab][k], sb["fields"][lab][k])
    if a.founder_spec is not None:
        assert a.spec() == b.spec()


def _roundtrip(pop, tmp_path, name="pop"):
    path = pop.save(tmp_path / name)
    return psg.Population.load(path)


# -- round trips ------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    {},                                                   # mosaic store, two islands
    {"storage": "dense"},                                 # dense, linked, keeps 2 generations
    {"storage": "dense", "storage_options": {"keep_last": None, "track_origin": True}},
    {"storage_options": {"mosaic_cache": 1}},
    {"storage_options": {"records": "replay"}},          # saved as records, continues replaying
])
def test_loaded_population_is_indistinguishable_and_continues(tmp_path, kw):
    pop = small_population(n=100, traits=rich_arch(), generations=3, **kw)
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    if kw.get("storage") != "dense":
        assert q.genome.cached_generations == pop.genome.cached_generations
    if kw.get("storage_options", {}).get("track_origin"):
        rows = pop.individuals.generation_slice(-1)
        np.testing.assert_array_equal(pop.genome.origin(rows), q.genome.origin(rows))
    pop.run(2)
    q.run(2)
    _same(pop, q, timing=False)


@pytest.mark.parametrize("storage,keep", [("dense", 3), ("dense", "all"), ("mosaic", 1)])
def test_keep_genotypes_is_restored(tmp_path, storage, keep):
    pop = psg.Population(genome=psg.GenomeMap.uniform(300, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Independent(n=60), traits=simple_arch(n_causal=40),
                         storage=storage, keep_genotypes=keep, seed=8).run(4)
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    assert q.genotypes_available() == pop.genotypes_available()
    for p in (pop, q):
        p.run(2)
    _same(pop, q, timing=False)
    assert q.genotypes_available() == pop.genotypes_available()


def test_inferred_structure_is_restored(tmp_path):
    # structured founders without structure=: the population infers one from the founders
    pop = psg.Population(genome=psg.GenomeMap.uniform(300, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Structured.islands(3, n=30, fst=0.05),
                         traits=simple_arch(n_causal=40), seed=9).run(1)
    assert pop.structure is not None
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    for p in (pop, q):
        p.run(2)
    _same(pop, q, timing=False)


def test_loaded_population_has_every_attribute_of_a_constructed_one(tmp_path):
    pop = small_population(n=40, demes=1, structure=None)
    q = _roundtrip(pop, tmp_path)
    assert set(vars(q)) == set(vars(psg.Population(genome=pop.map, founders=pop.founder_spec)))


def test_unlinked_dense_store_with_dropped_records(tmp_path):
    pop = small_population(n=100, demes=1, structure=None, linked=False, traits=simple_arch(),
                           generations=4)
    with pytest.raises(ValueError, match="dropped"):
        pop.genome.transmission(1)      # the precondition: records of old generations are gone
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    with pytest.raises(ValueError, match="dropped"):
        q.genome.transmission(1)
    pop.run(1)
    q.run(1)
    _same(pop, q, timing=False)


def test_retained_mosaic_cache_and_dense_retain_are_restored(tmp_path):
    pop = small_population(n=60, demes=1, structure=None, traits=simple_arch(), generations=4,
                           storage_options={"compose": "eager"})
    pop.genome.retain([1, 3])            # generation 1 was not cached; 3 stays
    assert pop.genome.cached_generations == [3]
    q = _roundtrip(pop, tmp_path, "mosaic")
    assert q.genome.cached_generations == [3]
    _same(pop, q)
    d = small_population(n=60, demes=1, structure=None, storage="dense",
                         storage_options={"keep_last": None}, generations=3)
    d.genome.retain([0, 3])
    q = _roundtrip(d, tmp_path, "dense")
    _same(d, q)
    assert [q.genome.has_genotypes(q.individuals.generation_slice(g)) for g in range(4)] == \
        [True, False, False, True]


def test_add_trait_after_load_matches(tmp_path):
    pop = small_population(n=100, traits=rich_arch(), generations=2)
    q = _roundtrip(pop, tmp_path)
    for p in (pop, q):
        p.add_trait("h", psg.Additive(var=0.3, n_causal=50), psg.Noise(var=0.7))
    _same(pop, q, timing=False)
    for p in (pop, q):
        p.run(1)
    _same(pop, q, timing=False)


def test_frozen_parameters_fields_and_group_draws_survive(tmp_path):
    arch = psg.Architecture()
    arch.trait("d", psg.Additive(var=0.3, n_causal=80), psg.Field(var=0.2, scale=1.5),
               psg.Group(by="deme", var=0.1), psg.Noise(var=0.4), link=psg.Threshold(prevalence=0.2))
    arch.trait("z", psg.Interaction(a="d.additive", b="d.group_deme", coef=0.5), psg.Noise(var=1.0))
    pop = psg.Population(genome=psg.GenomeMap.uniform(400, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Structured.grid(2, 2, n=40, fst_by_level=[0.05]),
                         traits=arch, structure=psg.Structure.grid(2, 2, n=40, m=0.1), seed=5)
    pop.run(2)
    assert pop.architecture.frozen and pop.architecture.state()["label_draws"]
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    pop.run(2)
    q.run(2)
    _same(pop, q, timing=False)


def test_pending_deme_map_is_restored(tmp_path):
    # structured founders onto one panmictic deme: a deme_map waits for the first run
    pop = psg.Population(genome=psg.GenomeMap.uniform(300, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Structured.islands(2, n=50, fst=0.05),
                         traits=simple_arch(n_causal=50),
                         structure=psg.Structure.panmictic(100), deme_map=0, seed=2)
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    pop.run(2)
    q.run(2)
    _same(pop, q, timing=False)


def test_split_deme_map_and_structure_change_continue(tmp_path):
    pop = small_population(n=60, demes=2, traits=simple_arch(n_causal=50), generations=1)
    pop.run(0, structure=psg.Structure.islands(3, n=40, m=0.0),
            deme_map=np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]))
    q = _roundtrip(pop, tmp_path)
    _same(pop, q)
    pop.run(2)
    q.run(2)
    _same(pop, q, timing=False)


def test_population_without_spec_saves_and_loads(tmp_path):
    m = psg.GenomeMap.uniform(200, n_chrom=1)
    f = psg.founders.Independent(n=50).generate(m, np.random.default_rng(3))
    f = psg.founders.Founders(haplotypes=psg.genome.FounderHaplotypes(f.haplotypes.block(0, 200),
                                                                      packed=True),
                              deme=f.deme, deme_names=f.deme_names, freq=f.freq,
                              attrs={"score": np.arange(50, dtype=np.int16)})
    pop = psg.Population(genome=m, founders=f, traits=simple_arch(n_causal=30), seed=4).run(1)
    with pytest.raises(SpecError):
        pop.spec()
    path = pop.save(tmp_path / "pop")
    assert read_manifest(path)["spec"] is None
    q = psg.Population.load(path)
    assert q.founders.haplotypes.packed
    assert q.founders.attrs["score"].dtype == np.int16
    _same(pop, q)
    pop.run(1)
    q.run(1)
    _same(pop, q, timing=False)


def test_recorder_outputs_round_trip(tmp_path):
    def rec(p, g):
        return {"mean": np.float64(0.5), "counts": np.arange(3), "pair": (1, 2.5),
                "by_deme": {0: 1.0, 1: float("nan")}}

    pop = small_population(n=60, demes=1, structure=None, generations=0)
    pop.run(1, recorders=rec)
    q = _roundtrip(pop, tmp_path)
    out = q.log[1]["recorders"]["rec"]
    assert out["pair"] == (1, 2.5) and set(out["by_deme"]) == {0, 1}
    np.testing.assert_array_equal(out["counts"], np.arange(3))
    assert out["counts"].dtype == np.arange(3).dtype
    _same(pop, q)

    pop.run(1, recorders={"bad": lambda p, g: object()})
    with pytest.warns(UserWarning, match="cannot be written as JSON"):
        q = _roundtrip(pop, tmp_path, "bad")
    assert "__repr__" in q.log[2]["recorders"]["bad"]


def test_from_spec_of_loaded_population_replays_it(tmp_path):
    pop = small_population(n=80, traits=rich_arch(), generations=2)
    q = _roundtrip(pop, tmp_path)
    same_population(psg.Population.from_spec(q.spec()), pop)


# -- the files --------------------------------------------------------------------------------

def test_layout_and_no_pickles(tmp_path):
    pop = small_population(n=80, traits=rich_arch(), generations=2)
    path = pop.save(tmp_path / "pop", founders="alleles")
    assert sorted(os.listdir(path)) == ["architecture.npz", "founders.npz", "genome.npz",
                                        "log.json", "manifest.json", "map.npz", "tables.npz",
                                        "values.npz"]      # no coordinates: islands have none
    m = read_manifest(path)
    assert m["format_version"] == FORMAT_VERSION and m["seed"] == pop.seed
    assert m["spec"] == json.loads(json.dumps(pop.spec()))
    assert m["generation_sizes"] == [160, 160, 160]
    for file, arrays in m["arrays"].items():
        with np.load(path / file, allow_pickle=False) as z:
            assert sorted(z.files) == sorted(arrays)
            for k in z.files:
                assert not z[k].dtype.hasobject
        with zipfile.ZipFile(path / file) as zf:
            assert all(n.endswith(".npy") for n in zf.namelist())
    # founders are stored bit-packed: one bit per allele
    f = m["arrays"]["founders.npz"]["haplotypes"]
    assert f["dtype"] == "|u1" and f["shape"] == [320, (600 + 7) // 8]
    # one transmission record per generation after the founders
    g = m["arrays"]["genome.npz"]
    assert {k.split("_")[0] for k in g} == {"t1", "t2"}


def test_checksums_detect_modified_arrays(tmp_path):
    pop = small_population(n=60, demes=1, structure=None, traits=simple_arch(), generations=1)
    path = pop.save(tmp_path / "pop")
    with np.load(path / "values.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays["v0"][0] += 1.0
    with open(path / "values.npz", "wb") as fh:
        np.savez(fh, **arrays)
    with pytest.raises(ValueError, match="checksum"):
        psg.Population.load(path)
    q = psg.Population.load(path, verify=False)
    assert q.values.get(*_first_value(q))[0] != pop.values.get(*_first_value(pop))[0]


def _first_value(p):
    t = p.values.traits()[0]
    comps = p.values.components(t)
    return (t, comps[0])


def test_overwrite_rules(tmp_path):
    pop = small_population(n=40, demes=1, structure=None, generations=1)
    path = pop.save(tmp_path / "pop")
    with pytest.raises(FileExistsError, match="overwrite"):
        pop.save(path)
    pop.run(1)
    pop.save(path, overwrite=True)
    assert psg.Population.load(path).n_generations == 3
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError, match="not a saved population"):
        pop.save(other, overwrite=True)
    assert (other / "keep.txt").exists()
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".")]   # no temporaries left


def test_compressed_save_loads(tmp_path):
    pop = small_population(n=60, demes=1, structure=None, traits=simple_arch(), generations=2)
    q = psg.Population.load(pop.save(tmp_path / "pop", compress=True))
    _same(pop, q)


def test_manifest_rejects_other_formats(tmp_path):
    pop = small_population(n=40, demes=1, structure=None)
    path = pop.save(tmp_path / "pop")
    m = json.loads((path / "manifest.json").read_text())
    m["format_version"] = FORMAT_VERSION + 1
    (path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="newer"):
        psg.Population.load(path)
    with pytest.raises(FileNotFoundError):
        psg.Population.load(tmp_path / "missing")


def test_io_wrappers(tmp_path):
    pop = small_population(n=40, demes=1, structure=None, generations=1)
    from popstatgensim.io import load_population, save_population

    path = save_population(pop, tmp_path / "pop2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same_population(pop, load_population(path))
