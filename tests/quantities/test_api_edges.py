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
