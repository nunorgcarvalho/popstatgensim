"""Family-structure tabulation of a cohort (cohort/family_structure.py)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import Cohort
from popstatgensim.cohort.family_structure import (UKB_FAMILY_COUNTS, compare_table,
                                                   family_structure)
from popstatgensim.mating import Mating, Offspring, Partners


@pytest.fixture(scope="module")
def pop():
    p = psg.Population(genome=psg.GenomeMap.human_like(300),
                       founders=psg.founders.Independent(n=400), seed=5,
                       mating=Mating(partners=Partners.preset("uk_1970"),
                                     offspring=Offspring.preset("uk_1970")))
    p.run(4)
    return p


@pytest.fixture(scope="module")
def cohort(pop):
    gen = np.asarray(pop.individuals.generation)
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(gen >= 3)
    return Cohort(pop, np.sort(rng.choice(pool, size=pool.size // 2, replace=False)))


def _brute_first_degree(pop, idx):
    mo, fa = np.asarray(pop.individuals.mother), np.asarray(pop.individuals.father)
    s = set(idx.tolist())
    po = sum((int(mo[i]) in s) + (int(fa[i]) in s) for i in idx.tolist())
    fs = sum(1 for a, b in itertools.combinations(idx.tolist(), 2)
             if mo[a] >= 0 and mo[a] == mo[b] and fa[a] == fa[b])
    return po, fs


def test_pedigree_counts_match_brute_force(pop, cohort):
    fsx = family_structure(cohort, classify="pedigree")
    po, fs = _brute_first_degree(pop, cohort.idx)
    assert fsx.pairs["PO"] == po
    assert fsx.pairs["FS"] == fs
    assert fsx.pairs["MZ"] == 0
    assert fsx.pairs == fsx.pairs_pedigree
    # full-sibling groups are complete cliques under pedigree truth
    assert sum(s * (s - 1) // 2 * c for s, c in fsx.fs_group_sizes.items()) == fs
    # families: offspring add up, 0-parent families are exactly the sib groups without parents
    assert fsx.rdr_offspring == sum(k[1] * v for k, v in fsx.families.items())
    assert sum(v for k, v in fsx.families.items() if k[1] >= 2) == \
        sum(fsx.fs_group_sizes.values())
    assert all(k[0] in (0, 1, 2) and k[1] >= 1 for k in fsx.families)
    assert all(k[1] >= 2 for k in fsx.families if k[0] == 0)
    assert fsx.family_members >= fsx.rdr_offspring
    assert fsx.related_individuals <= cohort.n


def test_king_classes_follow_the_truth_for_close_pairs(cohort):
    k = family_structure(cohort, classify="king")
    t = family_structure(cohort, classify="pedigree")
    # exact IBD never confuses first-degree relatives
    assert k.pairs["PO"] == t.pairs["PO"]
    assert k.pairs["FS"] == t.pairs["FS"]
    assert set(k.king_by_truth.get("PO", {})) <= {"PO"}
    assert set(k.king_by_truth.get("FS", {})) <= {"FS"}
    # second plus third degree is close to the truth pooled (realized kinship moves pairs
    # across the bounds both ways)
    pooled_k = k.pairs["deg2"] + k.pairs["deg3"]
    pooled_t = t.pairs["deg2"] + t.pairs["deg3"]
    assert abs(pooled_k - pooled_t) <= 0.25 * pooled_t + 5
    assert k.fs_group_sizes == t.fs_group_sizes


def test_compare_table_and_targets(cohort):
    t = family_structure(cohort, classify="pedigree")
    md = t.compare()
    assert md.startswith("| quantity |")
    assert "pairs deg2+3" in md and "FS groups of 2" in md
    two = compare_table([t.as_counts(), t.as_counts()])
    assert "±" in two
    u = UKB_FAMILY_COUNTS
    assert sum(u["pairs"].values()) == 106_923
    assert sum(u["fs_group_sizes"].values()) == 20_102
    assert sum(v for k, v in u["families"].items() if k[0] == 0) == 19_889
    assert sum(k[1] * v for k, v in u["families"].items()) == u["rdr_offspring"]
    d = t.to_dict()
    assert "0x2" in d["families"] or not t.families
