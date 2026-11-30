"""The resumable constraint kernel against a plain-Python reference (the alpha's _apply_constraints)."""

import numpy as np
import pytest

from popstatgensim.mating import _kernels as K
from popstatgensim.mating.pairing import GroupState, _constrain


class _UF:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.size[rx] < self.size[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        self.size[rx] += self.size[ry]
        return True


def reference(f, m, uf, seen, relative_of, forbid_cycles, window):
    """The alpha's _apply_constraints, with the relative check and window as parameters."""
    m = list(m)

    def ok(i, j):
        if i == j or (min(i, j), max(i, j)) in seen:
            return False
        if relative_of is not None and relative_of(i, j):
            return False
        return not (forbid_cycles and uf.find(i) == uf.find(j))

    acc, n_rej, n_drop = [], 0, 0
    for idx in range(len(f)):
        if not ok(f[idx], m[idx]):
            n_rej += 1
            for cand in range(idx + 1, min(len(f), idx + window + 1)):
                if ok(f[idx], m[cand]):
                    m[idx], m[cand] = m[cand], m[idx]
                    break
            else:
                n_drop += 1
                continue
        i, j = f[idx], m[idx]
        uf.union(i, j)
        seen.add((min(i, j), max(i, j)))
        acc.append((i, j))
    return acc, n_rej, n_drop


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("use_rel", [False, True])
@pytest.mark.parametrize("forbid_cycles", [True, False])
def test_kernel_matches_reference_over_rounds(seed, use_rel, forbid_cycles):
    rng = np.random.default_rng(seed)
    n_f = n_m = 60
    females = np.arange(n_f)
    males = np.arange(n_f, n_f + n_m)
    # "relatives": same block of 7 ids (dense enough to force many repairs and some drops)
    rel_of = (lambda i, j: (i % 7) == (j % 7)) if use_rel else None
    rel_vec = (lambda a, b: (a % 7) == (b % 7)) if use_rel else None
    window = int(rng.integers(1, 6))

    state = GroupState.new(n_f + n_m, 4)
    uf, seen = _UF(n_f + n_m), set()
    for k in range(4):
        take = n_f if k == 0 else int(rng.integers(5, n_f))
        f = rng.choice(females, take, replace=False).astype(np.int64)
        m = rng.choice(males, take, replace=False).astype(np.int64)
        ref_acc, ref_rej, ref_drop = reference(list(f), list(m), uf, seen, rel_of, forbid_cycles, window)
        om = m.copy()
        status, rej, drop = _constrain(f.copy(), om, state, rel_vec, forbid_cycles, window)
        got = list(zip(f[status == 1].tolist(), om[status == 1].tolist()))
        assert got == [(int(a), int(b)) for a, b in ref_acc]
        assert (rej, drop) == (ref_rej, ref_drop)
        assert [uf.find(x) for x in range(n_f + n_m)] == \
            [int(K.find(state.parent, x)) for x in range(n_f + n_m)]


def test_first_round_never_rejects_without_relatives():
    """Round 0 is a perfect matching of unmated individuals: nothing can be rejected."""
    rng = np.random.default_rng(1)
    f = np.arange(500, dtype=np.int64)
    m = rng.permutation(np.arange(500, 1000)).astype(np.int64)
    state = GroupState.new(1000, 1)
    status, rej, drop = _constrain(f, m.copy(), state, None, True, 32)
    assert np.all(status == 1) and rej == drop == 0
    assert np.all(state.n_mates == 1)


def test_add_edges_seeds_state():
    state = GroupState.new(4, 2)
    state.add_edges(np.array([0, 1]), np.array([2, 3]))
    assert K.find(state.parent, 0) == K.find(state.parent, 2)
    assert K.find(state.parent, 0) != K.find(state.parent, 1)
    # a repeat of (0, 2) and the cycle-closing pairs are rejected; (0, 3) is fine
    f = np.array([0, 0], np.int64)
    m = np.array([2, 3], np.int64)
    status, rej, drop = _constrain(f, m, state, None, True, 0)
    assert status.tolist() == [0, 1] and rej == 1 and drop == 1
