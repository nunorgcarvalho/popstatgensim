"""Structured founders: grid numbering, quadtree levels, F_ST by split level, admixture."""

import numpy as np
import pytest
from helpers.founders_reference import hudson_fst, r2_at_lag

from popstatgensim.core import SpecError
from popstatgensim.founders import Node, Structured
from popstatgensim.founders.structured import grid_levels
from popstatgensim.genome import GenomeMap


def test_grid_numbering_is_row_major():
    nx, ny = 3, 2
    s = Structured.grid(nx, ny, 2, [0.05, 0.01])
    f = s.generate(GenomeMap.uniform(16), np.random.default_rng(0))
    assert f.n_demes == nx * ny
    for k in range(nx * ny):
        ix, iy = k % nx, k // nx
        assert f.deme_names[k] == f"x{ix}y{iy}"
        rows = f.deme == k
        assert rows.sum() == 2
        assert np.all(f.attrs["x"][rows] == ix) and np.all(f.attrs["y"][rows] == iy)
    assert np.array_equal(s.coords, np.array([(k % nx, k // nx) for k in range(6)], float))


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 2), (4, 4), (3, 3), (3, 5), (2, 8), (5, 1),
                                   (6, 7), (8, 3)])
def test_quadtree_levels(nx, ny):
    levels = grid_levels(nx, ny)
    s = Structured.grid(nx, ny, 1, [0.01] * levels)
    depth = s.split_depth()
    assert s.n_leaves == nx * ny
    assert np.all(np.diag(depth) == levels)        # chains: every deme carries every level
    coords = s.coords.astype(int)
    for a in range(nx * ny):
        for lev in range(levels + 1):
            # the demes still together with `a` after `lev` levels form a rectangle ...
            cell = coords[depth[a] >= lev]
            (x0, y0), (x1, y1) = cell.min(axis=0), cell.max(axis=0)
            assert len(cell) == (x1 - x0 + 1) * (y1 - y0 + 1)
            # ... whose longer side is at most ceil(max(nx, ny) / 2^lev): the longer side of a
            # cell is halved at every level (the shorter one waits until it is comparable)
            assert max(x1 - x0, y1 - y0) + 1 <= -(-max(nx, ny) // 2**lev)
    exp = s.expected_fst()
    off = ~np.eye(nx * ny, dtype=bool)
    assert np.allclose(exp[off], 1 - 0.99 ** (levels - depth[off]))


def test_square_grid_is_the_plain_quadtree():
    s = Structured.grid(4, 4, 1, [0.05, 0.02])
    depth = s.split_depth()
    xy = s.coords.astype(int)
    for a in range(16):
        for b in range(16):
            if a != b:
                diff = (xy[a, 0] ^ xy[b, 0]) | (xy[a, 1] ^ xy[b, 1])
                assert depth[a, b] == 2 - int(np.log2(diff)) - 1   # highest differing bit


def test_grid_needs_one_fst_per_level():
    with pytest.raises(ValueError, match="needs 3 values"):
        Structured.grid(5, 2, 1, [0.1, 0.01])


@pytest.mark.parametrize("nx,ny,fst", [(4, 4, [0.05, 0.02]), (3, 3, [0.04, 0.02])])
def test_hudson_fst_by_split_level(nx, ny, fst):
    """Expected F_ST between demes split at level s: 1 - prod_{l >= s} (1 - fst_by_level[l])."""
    s = Structured.grid(nx, ny, 50, fst)
    f = s.generate(GenomeMap.unlinked_sites(20_000), np.random.default_rng(11))
    fr = f.deme_freq()
    exp, depth = s.expected_fst(), s.split_depth()
    d = nx * ny
    for lev in range(len(fst)):
        want = 1 - np.prod(1 - np.array(fst[lev:]))
        pairs = [(a, b) for a in range(d) for b in range(a + 1, d) if depth[a, b] == lev]
        assert pairs and all(np.isclose(exp[a, b], want) for a, b in pairs)
        est = np.mean([hudson_fst(fr[a], fr[b], 100, 100) for a, b in pairs])
        # single-pair estimates scatter ~2% (relative) at 20000 sites; the mean of pairs less
        assert abs(est / want - 1) < 0.06, (lev, est, want)


def test_hudson_fst_unequal_branches():
    tree = Node(children=(Node(fst=0.1, n=60),
                          Node(fst=0.02, children=(Node(fst=0.03, n=60), Node(fst=0.0, n=60)))))
    s = Structured(tree=tree, afs=("beta", 1.0, 1.0))
    exp = s.expected_fst()
    assert np.isclose(exp[0, 1], 0.5 * (0.1 + (1 - 0.98 * 0.97)))
    assert np.isclose(exp[1, 2], 0.5 * 0.03)
    f = s.generate(GenomeMap.unlinked_sites(30_000), np.random.default_rng(2))
    fr = f.deme_freq()
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        assert abs(hudson_fst(fr[a], fr[b], 120, 120) / exp[a, b] - 1) < 0.1


def test_islands_fst():
    s = Structured.islands(4, 40, 0.08)
    assert np.allclose(s.expected_fst()[~np.eye(4, dtype=bool)], 0.08)
    fr = s.generate(GenomeMap.unlinked_sites(20_000), np.random.default_rng(4)).deme_freq()
    est = np.mean([hudson_fst(fr[a], fr[b], 80, 80) for a in range(4) for b in range(a + 1, 4)])
    assert abs(est / 0.08 - 1) < 0.06


def test_admixture_array():
    q = np.tile([0.3, 0.7], (1000, 1))
    s = Structured.islands(2, 10, 0.3, admixture=q)
    m = GenomeMap.unlinked_sites(5000)
    f = s.generate(m, np.random.default_rng(7))
    p = s.leaf_freq(m.n_sites, np.random.default_rng(7))
    assert f.deme_names == ["deme0", "deme1", "admixed"]
    assert np.array_equal(f.deme, np.r_[np.zeros(10), np.ones(10), np.full(1000, 2)])
    anc0, anc1 = f.attrs["ancestry_deme0"], f.attrs["ancestry_deme1"]
    assert np.allclose(anc0 + anc1, 1) and np.all(anc0[:10] == 1) and np.all(anc1[10:20] == 1)
    assert np.allclose(anc0[20:], 0.3)
    pi = q[0] @ p
    adm = f.deme_freq()[2]
    resid = adm - pi                                 # Binomial(2000, pi) / 2000 noise only
    assert abs(resid.mean()) < 6 * np.sqrt(np.mean(pi * (1 - pi)) / 2000 / 5000)
    assert abs(np.mean(resid ** 2) / np.mean(pi * (1 - pi) / 2000) - 1) < 0.15
    # alleles are drawn independently per site: no admixture LD among the admixed founders
    rows = np.repeat(f.deme == 2, 2)
    r2, _ = r2_at_lag(f.haplotypes.block(0, 5000)[rows], 1)
    assert abs(r2.mean()) < 6 * np.sqrt(2.0) / 2000 / np.sqrt(r2.size)


def test_admixture_dirichlet():
    s = Structured.islands(3, 0, 0.1, admixture=("dirichlet", 1.0, 2.0, 5.0), n_admixed=4000)
    f = s.generate(GenomeMap.uniform(8), np.random.default_rng(1))
    assert f.n == 4000 and np.all(f.deme == 3) and "x" not in f.attrs
    q = np.stack([f.attrs[f"ancestry_deme{k}"] for k in range(3)], axis=1)
    assert np.allclose(q.sum(axis=1), 1)
    assert np.allclose(q.mean(axis=0), np.array([1, 2, 5]) / 8, atol=0.02)
    again = s.generate(GenomeMap.uniform(8), np.random.default_rng(1))
    assert np.array_equal(again.attrs["ancestry_deme2"], f.attrs["ancestry_deme2"])


def test_admixed_grid_founders_have_no_coordinates():
    s = Structured.grid(2, 2, 3, [0.1], admixture=("dirichlet", 1.0), n_admixed=2)
    f = s.generate(GenomeMap.uniform(8), np.random.default_rng(0))
    assert f.deme_names[-1] == "admixed" and f.n == 14
    assert np.all(np.isnan(f.attrs["x"][f.deme == 4])) and not np.any(np.isnan(f.attrs["x"][:12]))


def test_explicit_leaf_demes_and_names():
    tree = Node(children=(Node(name="b", n=1, deme=1), Node(name="a", n=2, deme=0)))
    s = Structured(tree=tree)
    assert s.deme_names() == ["a", "b"]
    f = s.generate(GenomeMap.uniform(8), np.random.default_rng(0))
    assert np.array_equal(f.deme, [0, 0, 1])
    with pytest.raises(SpecError, match="every leaf"):
        Structured(tree=Node(children=(Node(n=1, deme=0), Node(n=1))))
