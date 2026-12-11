"""Exported sample identities: ids, families, withdrawn placeholders, sexes and birth years.

Everything here is generated from the simulated cohort and named random streams; nothing is
copied from any real release. The mapping back to the simulation (global index per exported
row) is truth and goes only to the truth sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .coding import UNKNOWN_SEX
from .layout import IdScheme

__all__ = ["SampleIds", "make_sample_ids", "pedigree_components", "birth_years"]


@dataclass(frozen=True)
class SampleIds:
    """The exported identity of every cohort member, in cohort order.

    Attributes
    ----------
    idx : (n,) int64
        Global indices (simulation truth; never written outside the truth sidecar).
    fid, iid : (n,) str
        Ids as written in genotype files (withdrawn samples: their negative placeholders).
    withdrawn : (n,) bool
        Samples that appear in genotype files only, under placeholders.
    sex : (n,) int8
        Sex as written everywhere: 1 male, 0 female, -1 unknown (`UNKNOWN_SEX`).
    """

    idx: np.ndarray
    fid: np.ndarray
    iid: np.ndarray
    withdrawn: np.ndarray
    sex: np.ndarray

    @property
    def n(self) -> int:
        return int(self.idx.size)

    @property
    def released(self) -> np.ndarray:
        """(n,) bool: samples that appear in tables (not withdrawn)."""
        return ~self.withdrawn


def _distinct_ints(rng: np.random.Generator, n: int, lo: int, hi: int) -> np.ndarray:
    """``n`` distinct random integers in ``[lo, hi)``, in random order."""
    if n > hi - lo:
        raise ValueError(f"cannot draw {n} distinct ids from {hi - lo} values; "
                         f"increase IdScheme.digits")
    return lo + rng.choice(hi - lo, size=n, replace=False, shuffle=True).astype(np.int64)


def pedigree_components(pop, idx) -> np.ndarray:
    """(n,) int64 component label of each of ``idx``: individuals connected through parent
    links among ``idx`` (a parent outside ``idx`` does not connect its children)."""
    idx = np.asarray(idx, dtype=np.int64)
    n = idx.size
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    par = np.asarray(pop.individuals.parents_of(idx), dtype=np.int64).reshape(n, 2)
    order = np.argsort(idx, kind="stable")
    sorted_idx = idx[order]
    rows, cols = [], []
    for p in (par[:, 0], par[:, 1]):
        at = np.minimum(np.searchsorted(sorted_idx, p), n - 1)
        hit = sorted_idx[at] == p
        rows.append(np.flatnonzero(hit))
        cols.append(order[at[hit]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    # label each component by its first member, as the union-find this replaced did
    first = np.full(label.max() + 1, n, dtype=np.int64)
    np.minimum.at(first, label, np.arange(n))
    return first[label]


def make_sample_ids(cohort, scheme: IdScheme, streams, sex_unknown: float = 0.0) -> SampleIds:
    """The `SampleIds` of a cohort under ``scheme`` (streams ``"ids"``, ``"families"``,
    ``"withdrawn"``, ``"sex_unknown"`` of ``streams``)."""
    idx = np.asarray(cohort.idx, dtype=np.int64)
    n = idx.size
    rng = streams.get("ids")
    if scheme.style == "eid":
        lo = 10 ** (scheme.digits - 1)
        nums = _distinct_ints(rng, n, lo, 10 ** scheme.digits)
    else:
        nums = 1 + rng.permutation(n).astype(np.int64)
    iid = np.array([f"{scheme.prefix}{v:0{scheme.pad}d}" for v in nums.tolist()], dtype=object)
    if scheme.fid == "iid":
        fid = iid.copy()
    elif scheme.fid == "zero":
        fid = np.full(n, "0", dtype=object)
    else:
        comp = pedigree_components(cohort.pop, idx)
        labels, inv = np.unique(comp, return_inverse=True)
        fnum = 1 + streams.get("families").permutation(labels.size)
        fid = np.array([f"{scheme.family_prefix}{fnum[k]}" for k in inv.tolist()], dtype=object)
    withdrawn = np.zeros(n, dtype=bool)
    if scheme.withdrawn:
        if scheme.withdrawn > n:
            raise ValueError(f"withdrawn={scheme.withdrawn} exceeds the cohort size {n}")
        rows = np.sort(streams.get("withdrawn").choice(n, scheme.withdrawn, replace=False))
        withdrawn[rows] = True
        ph = np.array([f"-{k + 1}" for k in range(rows.size)], dtype=object)
        iid[rows], fid[rows] = ph, ph
    sex = np.asarray(cohort.attr("sex")).astype(np.int8)
    if sex_unknown:
        k = int(round(sex_unknown * n))
        unk = streams.get("sex_unknown").choice(n, k, replace=False)
        sex = sex.copy()
        sex[unk] = UNKNOWN_SEX
    as_str = lambda a: a.astype(str) if a.size else np.zeros(0, dtype=str)  # noqa: E731
    return SampleIds(idx=idx, fid=as_str(fid), iid=as_str(iid), withdrawn=withdrawn, sex=sex)


def birth_years(pop, idx, rng: np.random.Generator, window: tuple[int, int],
                mother_age: tuple[int, int] = (20, 40), father_min_age: int = 18) -> np.ndarray:
    """(n,) int64 synthetic years of birth of ``idx``, consistent with the pedigree.

    Founders (no recorded parents) are born uniformly within 15 years (in a later generation,
    around that generation's mean); a child is born when its mother is aged
    Uniform{``mother_age``} and its father at least ``father_min_age``. Every
    individual of the population gets a year (so ages agree across cohorts of one export), and
    the years are shifted so the latest generation among ``idx`` is centered in ``window``
    (first, last); its spread comes from the parental ages, so it may be narrower or wider
    than the window. Parents are therefore always older than their children by at least
    ``min(mother_age[0], father_min_age)`` years (pipelines tell parent from child by age).
    """
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    mother, father = np.asarray(ind.mother), np.asarray(ind.father)
    yob = np.zeros(gen.size, dtype=np.int64)
    a, b = mother_age
    for g in range(int(gen.max()) + 1 if gen.size else 0):
        rows = np.flatnonzero(gen == g)
        has = (mother[rows] >= 0) & (father[rows] >= 0)
        c, f = rows[has], rows[~has]
        if c.size:
            y = yob[mother[c]] + rng.integers(a, b + 1, size=c.size)
            yob[c] = np.maximum(y, yob[father[c]] + father_min_age)
        if f.size:      # founders; in a later generation, born around their generation's mean
            base = int(round(float(np.mean(yob[c])))) - 7 if c.size else g * (a + b) // 2
            yob[f] = base + rng.integers(0, 16, size=f.size)
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    last = gen[idx] == gen[idx].max()
    center = 0.5 * (window[0] + window[1])
    shift = int(round(center - float(np.mean(yob[idx][last]))))
    return yob[idx] + shift
