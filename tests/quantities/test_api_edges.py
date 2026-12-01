"""API rough edges found by the tutorial notebooks: each test names the integration-design
section it follows (3.2 roles, 3.5 where a request is measured, ...)."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q


def _pop(seed=5, n=300, sites=200, generations=3):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=60), psg.Noise(var=0.5))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.4), offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.uniform(sites, n_chrom=2, morgans=2.0),
                          founders=psg.founders.Independent(n=n), traits=arch, mating=mating,
                          seed=seed).run(generations)


@pytest.fixture(scope="module")
def pop():
    return _pop()


def _gen(pop):
    return np.asarray(pop.individuals.generation)


# -- 1. where a request is measured (design 3.5) -------------------------------------------------

def test_no_cohort_no_generation_is_the_latest_generation(pop):
    gen = _gen(pop)
    last = np.flatnonzero(gen == gen.max())
    m = Q.measure(pop, "mean(y)")
    assert m.n_units == last.size and m.n_units < pop.individuals.n
    assert m.value == pytest.approx(Q.measure(pop, "mean(y)", last).value)
    # also through a batch, a request dict and a measurement dict
    assert Q.evaluate(pop, None, ["mean(y)"])[0].n_units == last.size
    assert Q.evaluate(pop, None, [{"id": "a", "quantity": "mean(y)"}])[0].n_units == last.size


def test_a_cohort_or_a_generation_in_on_is_not_overridden(pop):
    n = pop.individuals.n
    assert Q.measure(pop, "mean(y)", np.arange(n)).n_units == n          # a named cohort: as given
    allg = pop.cohort(generations=list(range(4)))
    assert Q.measure(pop, "mean(y)", allg).n_units == n                   # every generation, asked for
    gen = _gen(pop)
    first = Q.measure(pop, "mean(y)", on={"generation": 0})
    assert first.n_units == int((gen == 0).sum())
    each = Q.measure(pop, "mean(y)", on={"generation": "each"})
    assert each.index["labels"] == [0, 1, 2, 3] and each.n_units == [int((gen == g).sum()) for g in range(4)]
    assert Q.measure(pop, "mean(y)", on={"generation": -1}).n_units == int((gen == 3).sum())


def test_a_pair_statistic_without_on_is_at_the_latest_generation(pop):
    gen = _gen(pop)
    m = Q.measure(pop, "corr(y[i], y[j]; pairs=full_siblings)")
    each = Q.measure(pop, "corr(y[i], y[j]; pairs=full_siblings)", on={"generation": "each"})
    assert m.value == pytest.approx(each.value[-1]) and m.n_units == each.n_units[-1]
    # parents and offspring across generations: the pair's date is the younger member's
    po = Q.measure(pop, "count(; pairs=parent_offspring)")
    assert po.n_units == 2 * int((gen == gen.max()).sum())     # two parents each


def test_a_study_names_its_generation_or_cohort():
    """A study spec's measurement always names one (`on` has exactly a generation or a cohort), so
    the default of 3.5 serves direct callers of the quantity API."""
    from popstatgensim.checks.executors import run_one
    from popstatgensim.study import complete
    from helpers.study_sheets import traited

    sheet = traited()
    sheet["measurements"] = [{"id": "last", "quantity": "count(; where=generation >= 0)", "on": {"generation": -1}},
                             {"id": "each", "quantity": "mean(y)", "on": {"generation": "each"}}]
    recs, errs = run_one(complete(sheet))
    assert not errs
    by_id = {r["id"]: r for r in recs}
    assert by_id["last"]["value"] == by_id["each"]["n_units"][-1]
    with pytest.raises(Exception, match="exactly one key"):
        sheet["measurements"] = [{"id": "x", "quantity": "mean(y)", "on": {}}]
        complete(sheet)


# -- 2. nested roles: the design's g[mother(father)] (design 3.2) ----------------------------------

@pytest.mark.parametrize("given, canonical", [
    ("g[mother(father)]", "g[mother(father)]"),                    # the father's mother
    ("g[father.mother]", "g[mother(father)]"),                     # the dotted walk, same person
    ("g[mother.father]", "g[father(mother)]"),                     # the mother's father
    ("g[mother(mother)]", "g[mother(mother)]"),
    ("g[mother.mother]", "g[mother(mother)]"),
    ("g[father(mother(father))]", "g[father(mother(father))]"),
    ("f_hat[mother(i)]", "f_hat[mother(i)]"),
    ("f_hat[i.mother]", "f_hat[mother(i)]"),
    ("f_hat[i.mother.father]", "f_hat[father(mother(i))]"),
    ("Theta_hat[mother, father]", "Theta_hat[mother, father]"),
    ("Theta_hat[i.mother, i.father]", "Theta_hat[mother(i), father(i)]"),
    ("Theta_hat[mother(i),father(i)]", "Theta_hat[mother(i), father(i)]"),
    ("x_m[u.mother]", "x_m[mother(u)]"),
])
def test_roles_have_one_canonical_form(given, canonical):
    assert Q.parse(f"mean({given})")["args"] == [canonical]
    d = Q.parse(f"mean({canonical})")
    assert Q.parse(Q.format(d)) == d and Q.format(d) == f"mean({canonical})"


def test_a_nested_role_reads_the_named_relative():
    """A three-generation chain, by hand: the mother of the father is the paternal grandmother."""
    from popstatgensim.population import Pedigree

    # 0 = paternal grandmother, 1 = paternal grandfather, 2 = father, 3 = mother (a founder), 4 = child
    ped = Pedigree(np.array([-1, -1, 0, -1, 3]), np.array([-1, -1, 1, -1, 2]), np.array([0, 0, 1, 0, 2]))
    ids = np.array([4])
    assert Q.values(ped, "f_hat[mother(father)]", ids).shape == (1,)      # paternal grandmother (0)
    assert Q.values(ped, "n_offspring[mother(father)]", ids)[0] == 1      # person 0 has one child
    assert Q.values(ped, "n_offspring[father(father)]", ids)[0] == 1      # person 1 has one child
    assert Q.values(ped, "n_offspring[father]", ids)[0] == 1              # the father (2): the child
    assert Q.values(ped, "n_offspring[mother]", ids)[0] == 1
    assert (Q.values(ped, "n_offspring[mother(father)] - n_offspring[father.mother]", ids) == 0).all()
    with pytest.raises(ValueError, match="without one recorded"):         # the mother's father is not recorded
        Q.values(ped, "n_offspring[father(mother)]", ids)
    with pytest.raises(ValueError, match="without one recorded"):         # the mother has no mother
        Q.values(ped, "n_offspring[mother(mother)]", ids)
    with pytest.raises(ValueError, match="role is one of"):
        Q.parse("mean(g[uncle(father)])")


# -- 3. by=generation in a pair statistic is the pair's date (design 3.5) ------------------------

def test_by_generation_in_a_pair_statistic_is_the_younger_members(pop):
    everyone = pop.cohort(generations=[0, 1, 2, 3])
    for rel in ("parent_offspring", "full_siblings", "mates", "grandparent_grandchild"):
        a = Q.measure(pop, f"count(; pairs={rel}, by=generation)", everyone)
        # the younger member is j in a lineal relation, so by=generation is by=generation[j]
        if rel in ("parent_offspring", "grandparent_grandchild"):
            b = Q.measure(pop, f"count(; pairs={rel}, by=generation[j])", everyone)
            assert a.index["labels"] == b.index["labels"] and a.value == b.value
        # and it is the split on: {generation: each} makes (the pairs whose younger member is in it)
        d = Q.measure(pop, f"count(; pairs={rel})", on={"generation": "each"})
        assert {g: v for g, v in zip(a.index["labels"], a.value) if v} == \
            pytest.approx({g: v for g, v in zip(d.index["labels"], d.value) if v})
    # members of a pair in two generations: the pair is dated by the younger
    po = Q.measure(pop, "count(; pairs=parent_offspring, by=generation)", everyone)
    assert po.index["labels"] == [1, 2, 3]
    # a pair statistic still needs a role for any other individual variable
    with pytest.raises(ValueError, match="needs a role"):
        Q.measure(pop, "count(; pairs=full_siblings, by=sex)", everyone)
