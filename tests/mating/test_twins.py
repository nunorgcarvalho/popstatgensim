"""Twins: the draw, identical genomes, pedigree kinship and labels, and recruitment terms."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.mating import Mating, Offspring, Partners, Twins


def _pop(twins=None, *, n=2000, generations=3, seed=4, storage="auto", genome=None,
         birth_years=None):
    genome = psg.GenomeMap.human_like(200) if genome is None else genome
    m = Mating(offspring=Offspring.preset("ukb_parents"), partners=Partners.preset("ukb_parents"),
               twins=twins)
    pop = psg.Population(genome=genome, founders=psg.founders.Independent(n=n), mating=m,
                         seed=seed, storage=storage, birth_years=birth_years)
    pop.run(generations)
    return pop


def _second_mz(pop):
    co = np.asarray(pop.individuals.attrs["co_twin"])
    mz = np.asarray(pop.individuals.attrs["twin_mz"])
    b = np.flatnonzero((mz == 1) & (co >= 0) & (co < np.arange(co.size)))
    return co[b], b


# -- the draw ----------------------------------------------------------------------------------

def test_draw_pairs_children_of_one_union_and_reports_shares():
    rng = np.random.default_rng(1)
    union = rng.integers(0, 3000, 8000)
    co, mz, diag = Twins(mz=0.1, dz=0.2).draw(union, np.random.default_rng(2))
    has = np.flatnonzero(co >= 0)
    assert np.all(co[co[has]] == has)                      # symmetric
    assert np.all(union[co[has]] == union[has])            # same union
    assert np.all(mz[has] == mz[co[has]]) and np.all(mz[co < 0] == -1)
    assert diag["twin_births"] == has.size // 2
    assert diag["mz_pairs"] == int((mz == 1).sum()) // 2
    assert diag["twin_births"] + diag["births"] == union.size
    assert 0 < diag["twin_birth_share"] < 0.3              # below the rate: only and last children
    assert 0.2 < diag["mz_pairs"] / diag["twin_births"] < 0.47


def test_draw_is_empty_without_twins_and_validates():
    co, mz, diag = Twins().draw(np.zeros(10, int), np.random.default_rng(0))
    assert (co == -1).all() and (mz == -1).all() and diag["twin_births"] == 0
    with pytest.raises(ValueError):
        Twins(mz=0.7, dz=0.4)
    with pytest.raises(ValueError):
        Twins(mz=-0.1)


# -- the population ----------------------------------------------------------------------------

def test_twins_leave_every_other_draw_unchanged():
    """The first generation made with twins is the one made without, but for the sexes and
    genomes of second identical twins (later generations differ: their sexes enter mating)."""
    a = _pop(None, generations=1)
    b = _pop(Twins(mz=0.05, dz=0.05), generations=1)
    assert "co_twin" not in a.individuals.attrs
    for col in ("mother", "father", "union", "deme"):
        np.testing.assert_array_equal(getattr(a.individuals, col), getattr(b.individuals, col))
    first, second = _second_mz(b)
    assert second.size > 10
    other = np.setdiff1d(np.arange(a.individuals.n), second)
    np.testing.assert_array_equal(a.individuals.sex[other], b.individuals.sex[other])
    np.testing.assert_array_equal(b.individuals.sex[second], b.individuals.sex[first])
    # genomes of everyone outside identical twins' lines of descent are the same
    g1 = b.individuals.generation_slice(1)
    keep = np.setdiff1d(np.arange(g1.start, g1.stop), second)
    np.testing.assert_array_equal(a.genome.genotypes(keep), b.genome.genotypes(keep))


@pytest.mark.parametrize("storage", ["auto", "dense"])
def test_identical_twins_have_one_genome(storage):
    pop = _pop(Twins(mz=0.05, dz=0.05), storage=storage)
    last = pop.individuals.generation_slice(-1)          # a dense store keeps the latest
    first, second = _second_mz(pop)
    keep = second >= last.start
    first, second = first[keep], second[keep]
    np.testing.assert_array_equal(pop.genome.haplotypes(first), pop.genome.haplotypes(second))
    co = np.asarray(pop.individuals.attrs["co_twin"])
    mz = np.asarray(pop.individuals.attrs["twin_mz"])
    dz = np.flatnonzero((mz == 0) & (co > np.arange(co.size)))
    dz = dz[dz >= last.start]
    assert dz.size > 10
    same = (pop.genome.genotypes(dz) == pop.genome.genotypes(co[dz])).mean()
    assert same < 0.9                                       # fraternal twins are siblings


def test_unlinked_map_clones_too():
    pop = _pop(Twins(mz=0.1), genome=psg.GenomeMap.unlinked_sites(300), n=600, generations=1)
    first, second = _second_mz(pop)
    assert second.size
    np.testing.assert_array_equal(pop.genome.genotypes(first), pop.genome.genotypes(second))


def test_twins_share_their_birth_year():
    pop = _pop(Twins(mz=0.04, dz=0.04), birth_years=psg.population.BirthYearModel(
        method="forward", couple_sd=4.3))
    co = np.asarray(pop.individuals.attrs["co_twin"])
    y = np.asarray(pop.individuals.attrs["birth_year"])
    has = np.flatnonzero(co >= 0)
    assert has.size > 20
    np.testing.assert_array_equal(y[has], y[co[has]])


def test_save_and_load_keep_twins(tmp_path):
    pop = _pop(Twins(mz=0.05, dz=0.05), generations=2)
    q = psg.Population.load(pop.save(tmp_path / "p"))
    first, second = _second_mz(q)
    np.testing.assert_array_equal(q.genome.genotypes(first), q.genome.genotypes(second))
    np.testing.assert_array_equal(q.individuals.attrs["co_twin"], pop.individuals.attrs["co_twin"])
    assert q.mating == pop.mating


# -- pedigree kinship and labels ---------------------------------------------------------------

def test_pedigree_kinship_treats_identical_twins_as_one_genome():
    pop = _pop(Twins(mz=0.08, dz=0.04), generations=3)
    ped = pop.pedigree
    first, second = _second_mz(pop)
    assert ped.mz_pairs(first, second).all() and not ped.mz_pairs(first, first).any()
    np.testing.assert_allclose(ped.kinship(first, second), 0.5 * (1 + ped.inbreeding(first)))
    # a twin's child is related to the co-twin as to its parent
    mo, fa = np.asarray(ped.mother), np.asarray(ped.father)
    tw = np.zeros(ped.n, dtype=np.int64) - 1
    tw[second], tw[first] = first, second
    kids = np.flatnonzero((mo >= 0) & (tw[np.maximum(mo, 0)] >= 0))
    assert kids.size
    co_parent = tw[mo[kids]]
    np.testing.assert_allclose(ped.kinship(kids, co_parent), ped.kinship(kids, mo[kids]))
    # the matrix and the depth-bounded forms agree with the pairwise form
    sel = np.unique(np.concatenate([first[:30], second[:30], kids[:30], co_parent[:30]]))
    K = ped.kinship_matrix(sel).toarray()
    ii, jj = np.triu_indices(sel.size, 1)
    np.testing.assert_allclose(K[ii, jj], ped.kinship(sel[ii], sel[jj]))
    W = ped.kinship_matrix_within(sel, depth=3).toarray()
    np.testing.assert_allclose(W[ii, jj], ped.kinship_within(sel[ii], sel[jj], depth=3))
    np.testing.assert_allclose(W[ii, jj], K[ii, jj])       # founders within the window


def test_pair_types_and_family_structure_call_identical_twins_mz():
    from popstatgensim.cohort import family_structure
    from popstatgensim.cohort.relatedness import pair_types

    pop = _pop(Twins(mz=0.05, dz=0.05), generations=3)
    first, second = _second_mz(pop)
    pt = pair_types(pop.pedigree, first, second)
    assert set(pt["label"]) == {"MZ"} and (pt["degree"] == 0).all()
    fs = family_structure(pop.cohort(generation=-1))
    last = pop.individuals.generation_slice(-1)
    n_mz = int(((second >= last.start) & (second < last.stop)).sum())
    assert fs.pairs["MZ"] == fs.pairs_pedigree["MZ"] == n_mz > 0
    assert fs.king_by_truth["MZ"] == {"MZ": n_mz}


def test_pedigree_validates_twin_columns():
    from popstatgensim.population.pedigree import Pedigree

    mo = np.array([-1, -1, 0, 0, 0])
    fa = np.array([-1, -1, 1, 1, 1])
    gen = np.array([0, 0, 1, 1, 1])
    ok = Pedigree(mo, fa, gen, co_twin=[-1, -1, 3, 2, -1], twin_mz=[-1, -1, 1, 1, -1])
    assert ok.kinship(2, 3) == pytest.approx(0.5) and ok.kinship(2, 4) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        Pedigree(mo, fa, gen, co_twin=[-1, -1, 3, -1, -1], twin_mz=[-1, -1, 1, 1, -1])
    with pytest.raises(ValueError):
        Pedigree(mo, fa, gen, co_twin=[-1, -1, 3, 2, -1], twin_mz=[-1, -1, 1, 0, -1])


# -- recruitment -------------------------------------------------------------------------------

def test_twin_relations_and_enrich_twins():
    from popstatgensim.cohort import SamplingDesign
    from popstatgensim.cohort.ascertainment import _relation_hits

    pop = _pop(Twins(mz=0.05, dz=0.05), generations=2)
    first, second = _second_mz(pop)
    members = np.zeros(pop.individuals.n, dtype=bool)
    members[first] = True
    assert (_relation_hits(pop, members, "mz_twins")[second] == 1).all()
    assert (_relation_hits(pop, members, "dz_twins")[second] == 0).all()
    assert (_relation_hits(pop, members, "twins")[second] == 1).all()
    plain = SamplingDesign.preset("ukb_like_families_v2")
    assert plain.to_ascertainment() == SamplingDesign.preset(
        "ukb_like_families_v2", enrich_twins=0.0).to_ascertainment()
    d = SamplingDesign.preset("ukb_like_families_v2", enrich_twins=0.1).to_ascertainment()
    rel = d.stage("relatives")
    assert "twins" in rel.at_risk.relations
    assert rel.terms[-1].relation == ("twins",)
