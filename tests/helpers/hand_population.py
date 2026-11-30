"""Small populations built by hand for trait-engine tests (there is no Population orchestrator yet).

``HandPopulation`` holds the pieces a ``TraitContext`` is built from: a genome store with
founders, the ``Individuals`` and ``Unions`` tables, ``TraitValues`` and ``Streams``. Generations
are added with explicit parent arrays (or random monogamous pairs within demes).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from popstatgensim.core import Streams
from popstatgensim.genome import FounderHaplotypes, GenomeMap, make_store
from popstatgensim.population import Individuals, Pedigree, Unions
from popstatgensim.traits import TraitContext, TraitValues


@dataclass
class Founders:
    """Stand-in for the coming ``founders.Founders`` record (only what ``realize`` reads)."""

    haplotypes: FounderHaplotypes
    freq: np.ndarray
    deme: np.ndarray
    attrs: dict = field(default_factory=dict)


@dataclass
class HandPopulation:
    map: GenomeMap
    founders: Founders
    store: object
    table: Individuals
    unions: Unions
    values: TraitValues
    streams: Streams
    seed: int

    @property
    def p0(self) -> np.ndarray:
        return self.founders.freq

    def context(self, g: int = -1, **kw) -> TraitContext:
        return TraitContext(self.store, self.table, self.values, self.streams, self.p0, g, **kw)

    def evaluate(self, realized, g: int = -1) -> None:
        realized.evaluate(self.context(g), self.values)

    def add_generation(self, mother, father, deme=None, attrs=None) -> slice:
        """Append offspring of explicit (mother, father) global indices."""
        mother = np.asarray(mother, dtype=np.int64)
        father = np.asarray(father, dtype=np.int64)
        g = self.table.n_generations
        pairs, union_of = np.unique(np.stack([mother, father], 1), axis=0, return_inverse=True)
        u0 = self.unions.n
        self.unions.append(mother=pairs[:, 0], father=pairs[:, 1], generation=g,
                           n_offspring=np.bincount(union_of.reshape(-1), minlength=pairs.shape[0]))
        n = mother.size
        if deme is None:
            deme = self.table.deme[mother]
        self.store.add_generation(mother, father, self.streams.get("meiosis", g))
        return self.table.append(sex=np.arange(n) % 2, mother=mother, father=father,
                                 union=u0 + union_of.reshape(-1), deme=deme, attrs=attrs)

    def mate(self, offspring_per_pair: int = 2, attrs=None) -> slice:
        """Random monogamous pairs within demes of the latest generation, equal family sizes."""
        rng = np.random.default_rng([self.seed, self.table.n_generations])
        last = self.table.generation_slice(-1)
        ids = np.arange(last.start, last.stop)
        sex, deme = self.table.sex[last], self.table.deme[last]
        mothers, fathers = [], []
        for d in np.unique(deme):
            f = rng.permutation(ids[(sex == 0) & (deme == d)])
            m = rng.permutation(ids[(sex == 1) & (deme == d)])
            k = min(f.size, m.size)
            mothers.append(np.repeat(f[:k], offspring_per_pair))
            fathers.append(np.repeat(m[:k], offspring_per_pair))
        return self.add_generation(np.concatenate(mothers), np.concatenate(fathers), attrs=attrs)

    def pedigree(self) -> Pedigree:
        t = self.table
        mates = np.stack([self.unions.mother, self.unions.father], 1)
        return Pedigree(t.mother, t.father, t.generation, sex=t.sex, union=t.union, mates=mates)


def hand_population(n0: int = 200, n_sites: int = 300, generations: int = 0, seed: int = 1,
                    linked: bool = True, n_chrom: int = 2, demes: int = 1,
                    p_range=(0.05, 0.95), store_kind: str = "auto", founder_attrs=None,
                    **store_options) -> HandPopulation:
    """Founders with independent sites at frequencies ~ U(p_range), plus ``generations`` of
    random monogamous mating within demes (two offspring per pair, so sizes stay constant).

    Founder ``i`` is female when ``i`` is even and lives in deme ``(i // 2) % demes``.
    """
    rng = np.random.default_rng(seed)
    map = GenomeMap.uniform(n_sites, n_chrom=n_chrom) if linked else GenomeMap.unlinked_sites(n_sites)
    p = rng.uniform(*p_range, n_sites)
    alleles = (rng.random((2 * n0, n_sites)) < p).astype(np.uint8)
    fh = FounderHaplotypes(alleles)
    deme = ((np.arange(n0) // 2) % demes).astype(np.int32)
    founders = Founders(haplotypes=fh, freq=fh.allele_freq(), deme=deme)
    store = make_store(map, fh, kind=store_kind, **store_options)
    table, unions = Individuals(), Unions()
    table.append(sex=np.arange(n0) % 2, mother=np.full(n0, -1), father=np.full(n0, -1), union=-1,
                 deme=deme, attrs=founder_attrs)
    pop = HandPopulation(map=map, founders=founders, store=store, table=table, unions=unions,
                         values=TraitValues(table), streams=Streams(seed), seed=seed)
    for _ in range(generations):
        pop.mate()
    return pop
