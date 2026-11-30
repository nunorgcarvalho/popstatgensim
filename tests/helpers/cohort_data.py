"""Small simulated populations for the analysis-layer and IBD tests.

Built straight on the genome layer (founder haplotypes, a linked map, random monogamous families),
without the Population orchestrator, so the tests only depend on `genome`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from popstatgensim.genome import DenseStore, FounderHaplotypes, GenomeMap, MosaicStore, draw_transmission


@dataclass
class SmallPop:
    map: GenomeMap
    store: MosaicStore
    mother: np.ndarray        # (N,) int64 over all individuals, -1 for founders
    father: np.ndarray
    generation: np.ndarray    # (N,) int32
    family: np.ndarray        # (N,) int64 sibship label (unique per (mother, father)), -1 founders
    dense: DenseStore | None = None

    def last(self, k: int = 1) -> np.ndarray:
        """Global indices of the latest ``k`` generations."""
        s = self.store.generation_slices
        return np.arange(s[-k].start, s[-1].stop, dtype=np.int64)


def founder_alleles(rng, n_founders: int, m: int, ld: bool = False) -> np.ndarray:
    """(2 n_founders, m) uint8 founder haplotypes; with ``ld``, copies of a small panel with
    occasional switches so neighbouring sites are correlated."""
    k = 2 * n_founders
    p = rng.uniform(0.05, 0.95, size=m)
    if not ld:
        return (rng.random((k, m)) < p).astype(np.uint8)
    panel = (rng.random((8, m)) < p).astype(np.uint8)
    out = np.empty((k, m), dtype=np.uint8)
    for h in range(k):
        cur = rng.integers(8)
        for j in range(m):
            if rng.random() < 0.05:
                cur = rng.integers(8)
            out[h, j] = panel[cur, j] if rng.random() > 0.02 else 1 - panel[cur, j]
    return out


def small_pop(seed: int = 1, n_founders: int = 60, m: int = 300, n_chrom: int = 3,
              morgans: float = 3.0, generations: int = 2, families: int = 30, kids: int = 3,
              ld: bool = False, dense: bool = False, map: GenomeMap | None = None) -> SmallPop:
    """A population of ``generations`` generations of ``families`` monogamous couples with
    ``kids`` children each (the parents of generation g are drawn without replacement from
    generation g-1; couples need not be of opposite 'sex', which the genome layer ignores)."""
    rng = np.random.default_rng(seed)
    if map is None:
        map = GenomeMap.uniform(m, n_chrom=n_chrom, morgans=morgans)
    m = map.n_sites
    fh = FounderHaplotypes(founder_alleles(rng, n_founders, m, ld))
    store = MosaicStore(map, fh, mosaic_cache=1)
    dstore = DenseStore(map, fh, keep_last=None, track_origin=True) if dense else None
    mother = [np.full(n_founders, -1, dtype=np.int64)]
    father = [np.full(n_founders, -1, dtype=np.int64)]
    gen = [np.zeros(n_founders, dtype=np.int32)]
    fam = [np.full(n_founders, -1, dtype=np.int64)]
    next_fam = 0
    for g in range(1, generations + 1):
        last = store.generation_slices[-1]
        pool = rng.permutation(np.arange(last.start, last.stop))
        if pool.shape[0] < 2 * families:
            raise ValueError("generation too small for the requested number of couples")
        mo = np.repeat(pool[:families], kids)
        fa = np.repeat(pool[families:2 * families], kids)
        t = draw_transmission(map, 2 * mo.shape[0], rng)
        store.add_generation(mo, fa, None, transmission=t)
        if dstore is not None:
            dstore.add_generation(mo, fa, None, transmission=t)
        mother.append(mo)
        father.append(fa)
        gen.append(np.full(mo.shape[0], g, dtype=np.int32))
        fam.append(next_fam + np.repeat(np.arange(families, dtype=np.int64), kids))
        next_fam += families
    return SmallPop(map, store, np.concatenate(mother), np.concatenate(father),
                    np.concatenate(gen), np.concatenate(fam), dstore)
