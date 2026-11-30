"""DenseStore.from_arrays: rebuilding a dense store from its per-generation arrays (io.load)."""

from __future__ import annotations

import numpy as np
import pytest

from popstatgensim.genome import DenseStore, FounderHaplotypes, GenomeMap, Transmission


def _grow(store, rng, n_gen=4, n=20):
    for g in range(1, n_gen):
        rows = store.generation_slices[-1]
        mom = rng.integers(rows.start, rows.stop, n)
        dad = rng.integers(rows.start, rows.stop, n)
        store.add_generation(mom, dad, rng)


def _arrays(store):
    n_gen = store.n_generations
    mother, father, haps, recs, orig = [], [], [], [], []
    for g in range(n_gen):
        rows = store.generation_slices[g]
        m, f = store.parents(rows)
        mother.append(m)
        father.append(f)
        ok = store.has_genotypes(rows)
        haps.append(store.haplotypes(rows) if ok else None)
        orig.append(store.origin(rows) if ok and store.track_origin else None)
        try:
            recs.append(None if g == 0 else store.transmission(g))
        except ValueError:
            recs.append(None)
    return mother, father, haps, recs, orig


@pytest.mark.parametrize("unlinked,options", [
    (True, {"keep_last": 2}),
    (False, {"keep_last": 2, "track_origin": True}),
    (False, {"keep_last": None}),
])
def test_from_arrays_rebuilds_the_store(unlinked, options):
    rng = np.random.default_rng(1)
    m = GenomeMap.unlinked_sites(70) if unlinked else GenomeMap.uniform(70, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, (40, 70)))
    a = DenseStore(m, fh, **options)
    _grow(a, rng)
    mother, father, haps, recs, orig = _arrays(a)
    b = DenseStore.from_arrays(m, fh, mother, father, haps, recs,
                               orig if options.get("track_origin") else None, **options)
    assert b.generation_slices == a.generation_slices
    for g in range(a.n_generations):
        rows = a.generation_slices[g]
        assert b.has_genotypes(rows) == a.has_genotypes(rows)
        if a.has_genotypes(rows):
            np.testing.assert_array_equal(b.haplotypes(rows), a.haplotypes(rows))
            np.testing.assert_array_equal(b.parents(rows)[0], a.parents(rows)[0])
    # both continue identically
    for s in (a, b):
        _grow(s, np.random.default_rng(7), n_gen=2)
    rows = a.generation_slices[-1]
    np.testing.assert_array_equal(b.haplotypes(rows), a.haplotypes(rows))
    if options.get("track_origin"):
        np.testing.assert_array_equal(b.origin(rows), a.origin(rows))


def test_from_arrays_validates():
    rng = np.random.default_rng(2)
    m = GenomeMap.uniform(30)
    fh = FounderHaplotypes(rng.integers(0, 2, (10, 30)))
    a = DenseStore(m, fh)
    _grow(a, rng, n_gen=2, n=5)
    mother, father, haps, recs, _ = _arrays(a)
    with pytest.raises(ValueError, match="one entry per generation"):
        DenseStore.from_arrays(m, fh, mother, father, haps[:1], recs)
    bad = [h if h is None else h[:, :, :-1] for h in haps]
    with pytest.raises(ValueError, match="shape"):
        DenseStore.from_arrays(m, fh, mother, father, bad, recs)
    with pytest.raises(IndexError, match="out of range"):
        DenseStore.from_arrays(m, fh, [None, mother[1] + 5], father, haps, recs)
    short = Transmission(recs[1].start[:2], recs[1].offsets[:3] - recs[1].offsets[0],
                         recs[1].switches[:recs[1].offsets[2]])
    with pytest.raises(ValueError, match="gametes"):
        DenseStore.from_arrays(m, fh, mother, father, haps, [None, short])
    with pytest.raises(ValueError, match="track_origin"):
        DenseStore.from_arrays(m, fh, mother, father, haps, recs, None, track_origin=True)
