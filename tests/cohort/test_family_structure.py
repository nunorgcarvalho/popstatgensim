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
    # full siblings are called by their exact IBD: a pair of close relatives can sit on the
    # boundary of the KING cutoffs by chance, so allow one in a hundred
    assert abs(k.pairs["FS"] - t.pairs["FS"]) <= max(1, 0.01 * t.pairs["FS"])
    assert set(k.king_by_truth.get("PO", {})) <= {"PO"}
    fs_calls = k.king_by_truth.get("FS", {})      # a boundary pair may be called avuncular
    assert set(fs_calls) <= {"FS", "AV"} and sum(v for c, v in fs_calls.items() if c != "FS") <= 1
    # second plus third degree is close to the truth pooled (realized kinship moves pairs
    # across the bounds both ways)
    pooled_k = k.pairs["deg2"] + k.pairs["deg3"]
    pooled_t = t.pairs["deg2"] + t.pairs["deg3"]
    assert abs(pooled_k - pooled_t) <= 0.25 * pooled_t + 5
    # the sibship sizes agree up to the boundary pairs above (one pair moves a person between sizes)
    assert abs(sum(k.fs_group_sizes.values()) - sum(t.fs_group_sizes.values())) <= 2
    assert max(k.fs_group_sizes) == max(t.fs_group_sizes)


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


def test_ukb_like_cohort_version_2():
    """``simulation:ukb_like@2`` through the profiles: its design, window, yield and seeds."""
    from popstatgensim import profiles
    from helpers.ukb import ukb_simulation

    sim = ukb_simulation(2, generations=7)
    assert sim.label == "simulation:ukb_like@2+mods"
    sc = sim.cohort(400, population_seed=3, sampling_seed=1, genome=psg.GenomeMap.human_like(200))
    c = sc.cohort
    pop = c.pop
    assert sc.design == profiles.ascertainment("ukb_like@2").design()
    yob = np.floor(c.attr("birth_year"))
    assert yob.min() >= 1937 and yob.max() <= 1970
    # the window spans several generations (birth years drawn during the run)
    assert len(np.unique(c.attr("generation"))) >= 2
    assert pop.individuals.generation_sizes[0] >= 400 / sim.cohort_yield
    assert 0.5 * 400 < c.n < 2 * 400
    assert sc.enriched.any()
    fs = family_structure(c)
    assert fs.classify == "king" and fs.pairs["FS"] > 0
    again = sim.cohort(400, pop=pop, sampling_seed=1)
    np.testing.assert_array_equal(again.cohort.idx, c.idx)
    rec = profiles.build_record(again)["cohort"]
    assert rec["mode"] == "transport"      # the population is modified (+mods), not @2 itself


def test_ukb_like_cohort_version_1_is_reproducible():
    """``simulation:ukb_like@1`` gives the same cohort for fixed seeds (cohort size, pair counts
    and a digest of members, birth years and generations: references recorded at the migration
    to profiles, 2026-12-10)."""
    import hashlib

    from helpers.ukb import ukb_simulation

    def digest(c):
        h = hashlib.sha256()
        for a in (c.idx, c.attr("birth_year"), c.attr("generation")):
            h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
        return h.hexdigest()[:16]

    sim = ukb_simulation(1, generations=7)
    sc = sim.cohort(400, population_seed=3, sampling_seed=5, genome=psg.GenomeMap.human_like(200))
    c = sc.cohort
    assert c.pop.individuals.generation_sizes[0] >= 400 / sim.cohort_yield
    # the same as ukb_like_cohort(version=1) drew before the migration: the profile path is
    # bit-identical for versions 1 and 2
    assert c.n == 423
    assert dict(family_structure(c).pairs) == {"MZ": 0, "PO": 6, "FS": 15, "deg2": 10, "deg3": 51}
    assert digest(c) == "c74d6fdff690b8cd"


def test_compare_table_aligns_replicates_with_different_families():
    a = {"n": 1000, "pairs": {"MZ": 0, "PO": 5, "FS": 9, "deg2": 3, "deg3": 20},
         "related_individuals": 40, "fs_group_sizes": {2: 8, 3: 1},
         "families": {(0, 2): 8, (0, 3): 1, (2, 3): 1}, "rdr_offspring": 30,
         "family_members": 35}
    b = {**a, "fs_group_sizes": {2: 9}, "families": {(0, 2): 9}, "rdr_offspring": 30}
    tab = compare_table([a, b])
    row = [l for l in tab.split("\n") if l.startswith("| RDR offspring")][0]
    assert "| 300.00 ± 0.0 |" in row
