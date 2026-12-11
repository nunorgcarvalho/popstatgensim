"""Chunked delimited writes and vectorized pedigree components give the bytes and labels the
row-by-row versions gave."""

from types import SimpleNamespace

import numpy as np
import pytest

from popstatgensim.export import tables
from popstatgensim.export.samples import pedigree_components
from popstatgensim.export.tables import format_column, write_delimited


def _reference_write(path, columns, sep="\t", header=True, header_prefix="", missing="NA",
                     float_format=None):
    cols = [format_column(c, missing, float_format) for c in columns.values()]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if header:
            fh.write(header_prefix + sep.join(map(str, columns)) + "\n")
        for row in zip(*cols):
            fh.write(sep.join(row) + "\n")


def _table(n, seed=0):
    r = np.random.default_rng(seed)
    return {"a": r.integers(0, 10**9, n), "b": r.normal(size=n),
            "c": np.where(r.random(n) < 0.2, np.nan, r.random(n)),
            "d": np.array([f"x{v}" for v in r.integers(0, 99, n)], dtype=object),
            "e": r.random(n) < 0.5}


@pytest.mark.parametrize("n", [0, 1, 7, 1000])
@pytest.mark.parametrize("fmt", [None, ".4f"])
def test_chunked_write_is_byte_identical(tmp_path, monkeypatch, n, fmt):
    cols = _table(n)
    _reference_write(tmp_path / "ref.tsv", cols, float_format=fmt)
    monkeypatch.setattr(tables, "CHUNK_ROWS", 3)  # many chunks, last one partial
    write_delimited(tmp_path / "new.tsv", cols, float_format=fmt)
    assert (tmp_path / "new.tsv").read_bytes() == (tmp_path / "ref.tsv").read_bytes()


def test_failed_write_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "CHUNK_ROWS", 2)
    cols = {"a": np.array(["ok", "ok", "ok", "bad\tvalue"], dtype=object)}
    with pytest.raises(ValueError, match="delimiter"):
        write_delimited(tmp_path / "t.tsv", cols)
    assert list(tmp_path.iterdir()) == []


def _reference_components(pop, idx):
    idx = np.asarray(idx, dtype=np.int64)
    n = idx.size
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pos = {g: k for k, g in enumerate(idx.tolist())}
    for k, (m, f) in enumerate(pop.individuals.parents_of(idx).tolist()):
        for p in (m, f):
            j = pos.get(p)
            if j is not None:
                ra, rb = find(k), find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(k) for k in range(n)], dtype=np.int64)


def _pop(mother, father):
    mother, father = np.asarray(mother), np.asarray(father)

    def parents_of(idx):
        idx = np.asarray(idx)
        return np.stack([mother[idx], father[idx]], axis=1)

    return SimpleNamespace(individuals=SimpleNamespace(parents_of=parents_of))


def test_pedigree_components_match_union_find():
    r = np.random.default_rng(3)
    for n in (1, 5, 300):
        mother = np.full(n, -1)
        father = np.full(n, -1)
        for k in range(max(1, n // 3), n):         # parents are earlier individuals; many stay founders
            if r.random() < 0.7:
                mother[k], father[k] = r.integers(0, k, 2)
        pop = _pop(mother, father)
        for idx in (np.arange(n), r.permutation(n), np.sort(r.choice(n, max(1, n // 2), False))):
            got = pedigree_components(pop, idx)
            assert got.dtype == np.int64
            np.testing.assert_array_equal(got, _reference_components(pop, idx))


def test_pedigree_components_empty():
    assert pedigree_components(_pop([-1], [-1]), np.zeros(0, dtype=np.int64)).size == 0
