"""MosaicStore(records="replay"): records drawn again from the generation's stream state are
the stored records, bit for bit, and every result is the same."""

import numpy as np
import pytest
from genome.test_genome_store import tricky_map
from helpers.populations import rich_arch, same_population, small_population

from popstatgensim.core.rng import Streams
from popstatgensim.genome import FounderHaplotypes, MosaicStore
from popstatgensim.genome import store as store_mod


def _run(stores, rng, streams, n_gen, sizes, twins):
    """The same random generations, drawn by each store from its own copy of the stream."""
    s0 = stores[0]
    for g in range(1, n_gen + 1):
        n = sizes[g % len(sizes)]
        last = s0.generation_slices[-1]
        mother = rng.integers(last.start, last.stop, size=n)
        father = rng.integers(0, last.stop, size=n)
        clone = None
        if twins:                                  # offspring 2k+1 a clone of 2k, same parents
            clone = np.full(n, -1)
            k = np.arange(0, n - 1, 4)
            clone[k + 1] = k
            mother[k + 1], father[k + 1] = mother[k], father[k]
        for s in stores:
            s.add_generation(mother, father, streams.get("meiosis", g), clone=clone)


@pytest.mark.parametrize("resolution", ["tick", "site"])
@pytest.mark.parametrize("compose,trace", [("on_demand", True), ("on_demand", False),
                                           ("auto", True), ("eager", True)])
@pytest.mark.parametrize("twins", [False, True])
def test_replayed_records_give_the_stored_results(resolution, compose, trace, twins):
    rng = np.random.default_rng(3)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(120, map.n_sites), dtype=np.uint8))
    kw = dict(resolution=resolution, compose=compose, mosaic_cache=2, crossover_draw="stream")
    a = MosaicStore(map, fh, **kw)
    b = MosaicStore(map, fh, records="replay", **kw)
    a.trace_back = b.trace_back = trace
    _run([a, b], rng, Streams(9), n_gen=6, sizes=(60, 90, 70), twins=twins)
    for g in range(1, a.n_generations):
        assert isinstance(b._records[g], store_mod._ReplayRecord) and b._records[g].held is None
        assert a.transmission(g) == b.transmission(g)
    n = a.generation_slices[-1].stop
    for k in range(5):
        ids = np.sort(rng.choice(n, int(rng.integers(1, 40)), replace=False))
        if k == 2:
            last = a.generation_slices[-1]
            ids = np.arange(last.start, last.stop)
        assert np.array_equal(a.genotypes(ids), b.genotypes(ids))
        later = ids[ids >= a.generation_slices[1].start]          # founders have no meioses
        assert a.meioses(later) == b.meioses(later)
        if resolution == "tick":
            ma, mb = a.mosaics(ids), b.mosaics(ids)
            assert np.array_equal(ma.offsets, mb.offsets) and np.array_equal(ma.left, mb.left)
            assert np.array_equal(ma.founder, mb.founder)


def test_replay_is_ignored_by_keyed_draws_and_checked():
    rng = np.random.default_rng(1)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(40, map.n_sites), dtype=np.uint8))
    with pytest.raises(ValueError, match="records"):
        MosaicStore(map, fh, records="dropped")
    k = MosaicStore(map, fh, crossover_draw="keyed", records="replay")
    _run([k], rng, Streams(2), n_gen=2, sizes=(20,), twins=False)
    assert not isinstance(k._records[1], store_mod._ReplayRecord)


def test_population_with_replayed_records_is_the_same():
    stream = {"crossover_draw": "stream"}       # replay applies to stream-mode records
    a = small_population(n=100, traits=rich_arch(), generations=4, storage_options=stream)
    b = small_population(n=100, traits=rich_arch(), generations=4,
                         storage_options={**stream, "records": "replay"})
    assert b.genome.records == "replay"
    assert isinstance(b.genome._records[-1], store_mod._ReplayRecord)
    same_population(a, b)
