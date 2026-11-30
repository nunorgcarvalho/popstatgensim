"""Pedigrees for the pedigree and relatives tests, built from plain arrays.

Not a test module: imported by test_pedigree.py and test_relatives.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from popstatgensim.population.pedigree import Pedigree


def random_population(n_per_gen=40, n_gen=4, p_second_round=0.4, seed=1):
    """A small non-monogamous population as Individuals-like and Unions-like namespaces.

    Each generation pairs females and males at random (round 0), then re-pairs a fraction
    of each sex with a new partner (round 1). Children pick a union uniformly, so family
    sizes vary and some unions stay childless. Small sizes make close inbreeding and mate
    graph loops likely, which is what the tests want.
    """
    rng = np.random.default_rng(seed)
    sex = list(rng.integers(0, 2, n_per_gen))
    mother = [-1] * n_per_gen
    father = [-1] * n_per_gen
    generation = [0] * n_per_gen
    union = [-1] * n_per_gen
    u_mother, u_father, u_round, u_gen = [], [], [], []
    start = 0
    for g in range(1, n_gen):
        idx = np.arange(start, start + n_per_gen)
        sx = np.asarray(sex)[idx]
        fem, mal = rng.permutation(idx[sx == 0]), rng.permutation(idx[sx == 1])
        k = min(fem.size, mal.size)
        couples = {(int(f), int(m)): 0 for f, m in zip(fem[:k], mal[:k])}
        n2 = int(round(p_second_round * k))
        for f, m in zip(rng.choice(fem, n2, replace=False), rng.choice(mal, n2, replace=False)):
            couples.setdefault((int(f), int(m)), 1)
        first_union = len(u_mother)
        for (f, m), r in couples.items():
            u_mother.append(f)
            u_father.append(m)
            u_round.append(r)
            u_gen.append(g)
        pick = rng.integers(first_union, len(u_mother), n_per_gen)
        for u in pick:
            mother.append(u_mother[u])
            father.append(u_father[u])
            union.append(int(u))
            generation.append(g)
            sex.append(int(rng.integers(0, 2)))
        start += n_per_gen
    individuals = SimpleNamespace(
        mother=np.array(mother, dtype=np.int64), father=np.array(father, dtype=np.int64),
        generation=np.array(generation, dtype=np.int32), sex=np.array(sex, dtype=np.int8),
        union=np.array(union, dtype=np.int64),
    )
    unions = SimpleNamespace(
        mother=np.array(u_mother, dtype=np.int64), father=np.array(u_father, dtype=np.int64),
        round=np.array(u_round, dtype=np.int32), generation=np.array(u_gen, dtype=np.int32),
    )
    return individuals, unions


def random_pedigree(**kwargs) -> Pedigree:
    ind, uni = random_population(**kwargs)
    return Pedigree.from_individuals(ind, uni)


def mating_chain_pedigree(n_matings: int):
    """Parents 0..n joined by a mate chain 0--1--...--n; A is a child of the first mating
    and B of the last, so A and B are joined by one mating chain of ``n_matings`` matings
    and by no blood path: full, half, step and step-step siblings for 1, 2, 3, 4.
    """
    n_par = n_matings + 1
    n = n_par + 2
    a, b = n_par, n_par + 1
    mother = np.full(n, -1)
    father = np.full(n, -1)
    generation = np.zeros(n, dtype=int)
    generation[[a, b]] = 1
    mother[a], father[a] = 0, 1
    mother[b], father[b] = n_par - 2, n_par - 1
    mates = [[k, k + 1] for k in range(n_matings)]
    return Pedigree(mother, father, generation, mates=mates), a, b


def build(parents: dict, n: int, mates=None, mate_round=None) -> Pedigree:
    """Hand-built pedigree from {child: (mother, father)}; generations inferred."""
    mother = np.full(n, -1)
    father = np.full(n, -1)
    for c, (m, f) in parents.items():
        mother[c], father[c] = m, f
    gen = np.zeros(n, dtype=int)
    for _ in range(n):
        for c, (m, f) in parents.items():
            gen[c] = max(gen[m], gen[f]) + 1
    return Pedigree(mother, father, gen, mates=mates, mate_round=mate_round)
