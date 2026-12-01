"""Data plumbing the first toy verification run exposed: what a request reads (retention of a
dense store), the anchoring of pairs that span generations, the founders' missing parents, an
undetermined slope and the genetic degree."""

from __future__ import annotations

import math

import numpy as np
import pytest

from popstatgensim.population.pedigree import Pedigree
from popstatgensim.quantities import measure, reads
from popstatgensim.study import complete, run_study

from study.test_retention import keep, sheet

RELS = "parent_offspring+full_siblings+grandparent_grandchild+avuncular+first_cousins+unrelated"
N_GEN = 5


def _one(quantity, generation=-1, n_gen=N_GEN):
    s = sheet(n_gen=n_gen, measurements=[{"id": "r", "quantity": quantity,
                                          "on": {"generation": generation}}])
    return s, run_study(s).measurements[0]


# -- what a request reads: the requests of the toy run ------------------------------------------

@pytest.mark.parametrize("quantity, kept", [
    ({"stat": "corr", "args": ["h_p[i]", "e[j]"], "pairs": RELS, "members": "anchored"}, 3),
    ({"stat": "corr", "args": ["h_m[i]", "e[j]"], "pairs": RELS, "members": "anchored"}, 3),
    ({"stat": "sd", "args": ["A"], "pairs": RELS, "pool": True, "members": "anchored"}, 3),
    ({"stat": "slope", "args": ["y[i] * y[j]", "A", "Theta"], "pairs": RELS, "pool": True,
      "members": "anchored"}, "all"),
    ({"stat": "sd", "args": ["pi"], "pairs": RELS, "pool": True, "members": "anchored"}, "all"),
    ({"stat": "sd", "args": ["Theta"], "pairs": RELS, "pool": True}, "all"),
])
def test_a_request_of_pairs_spanning_generations_makes_the_store_keep_the_relatives(quantity, kept):
    s = sheet(n_gen=N_GEN, measurements=[{"id": "r", "quantity": quantity, "on": {"generation": -1}}])
    assert keep(complete(s)) == kept
    run_study(s)                                           # no MissingDataError


def test_what_pairs_and_ibd_variables_read():
    r = reads({"stat": "mean", "args": ["x[i]"], "pairs": "grandparent_grandchild"})
    assert r["back"] == 2                                  # anchored by default: the grandparent
    assert reads({"stat": "mean", "args": ["x[i]"], "pairs": "full_siblings"})["back"] == 0
    assert reads({"stat": "mean", "args": ["x[i]"], "pairs": "grandparent_grandchild",
                  "members": "both"})["back"] == 0
    assert reads({"stat": "mean", "args": ["x[i]"], "pairs": "mates", "members": "parents"})["back"] == 1
    # IBD follows the transmission records back to the baseline (generation 0 by default)
    assert reads({"stat": "mean", "args": ["pi"], "pairs": "full_siblings"})["since"] == 0
    assert reads({"stat": "mean", "args": ["pi"], "pairs": "full_siblings",
                  "base_generation": 3})["since"] == 3
    assert reads("var(g)")["since"] is None


def test_a_baseline_late_in_the_run_needs_only_the_generations_after_it():
    q = {"stat": "sd", "args": ["pi"], "pairs": "full_siblings", "base_generation": 3}
    assert keep(complete(sheet(n_gen=N_GEN, measurements=[{"id": "r", "quantity": q,
                                                           "on": {"generation": -1}}]))) is None


# -- pairs are dated by their younger member -----------------------------------------------------

def test_pairs_spanning_generations_are_anchored_at_the_younger_member_by_default():
    _, m = _one("fraction(generation[j] - generation[i] == 1; pairs=parent_offspring)")
    assert m.n_units > 0 and m.value == 1.0                # R4
    _, m = _one("max(abs(d_lin - abs(generation[i] - generation[j])); pairs=grandparent_grandchild)")
    assert m.n_units > 0 and m.value == 0.0                # eq:lineal-dist
    _, m = _one("cov(g[j], g[i]; pairs=mother_offspring)", generation=1)
    assert m.n_units > 0                                   # fig:path-diagram-example
    # members=both asks for both in the generation, which a parent and offspring never are
    _, m = _one("fraction(generation[j] - generation[i] == 1; pairs=parent_offspring, members=both)")
    assert m.n_units == 0 and m.value is None


def test_pairs_within_a_generation_keep_both_members_in_the_cohort_by_default():
    from popstatgensim.quantities.units import default_members
    assert default_members("full_siblings") == "both" and default_members("mates") == "both"
    assert default_members("all_pairs") == "both"
    assert default_members("avuncular") == "anchored" == default_members("parent_offspring")


# -- founders have no parents ----------------------------------------------------------------------

def test_a_variable_that_reads_a_parent_has_no_units_for_founders():
    _, m = _one("var(x_perp; by=site)", generation=0, n_gen=4)
    assert all(v is None for v in m.value) and set(m.n_units) == {0}
    _, m = _one("var(x_perp_u; by=site)", generation=0, n_gen=4)
    assert all(v is None for v in m.value) and set(m.n_units) == {0}
    _, m = _one("var(x_perp; over=units_and_sites)", generation=0, n_gen=4)
    assert m.value is None and m.n_units == 0
    # later generations keep their parents' generation (retention reads it)
    s, m = _one("var(x_perp; by=site)", generation=1, n_gen=4)
    assert min(m.n_units) > 0 and all(math.isfinite(v) for v in m.value)
    assert keep(complete(s)) == "all"                      # generations 0 and 1 of 4


# -- an undetermined slope -----------------------------------------------------------------------------

def test_a_slope_without_a_determined_solution_is_null_with_its_unit_count():
    for q in ("slope(y ~ f_hat)", "slope(y ~ g + 2*g)", "slope(y/0 ~ g)"):
        _, m = _one(q, generation=1, n_gen=3)
        assert all(v is None for v in m.value) and all(e is None for e in m.se), q
        assert all(n == 60 for n in m.n_units), q
    _, m = _one("slope(y ~ g)", generation=1, n_gen=3)
    assert all(v is not None for v in m.value)


# -- the genetic degree ----------------------------------------------------------------------------------

def _pedigree():
    rows = [("a", 0, None, None), ("b", 0, None, None), ("c", 0, None, None), ("d", 0, None, None),
            ("s1", 1, "a", "b"), ("s2", 1, "a", "b"), ("h", 1, "a", "d"), ("u", 1, None, None),
            ("o", 2, "s1", "u")]
    return Pedigree.from_spec({"schema": "psgs.pedigree/1", "individuals": [
        {"id": k, "generation": g, **({"mother": m} if m else {}), **({"father": f} if f else {})}
        for k, g, m, f in rows]})


def test_the_genetic_degree_is_the_coalescence_path_length_not_a_function_of_the_kinship():
    ped = _pedigree()

    def deg(var, x, y):
        return measure(ped, f"mean({var}; pairs=all_pairs)", ped.index([x, y])).value

    # full siblings: paths of length 2, minus one; half siblings 2; parent-offspring 1; avuncular 2
    # (the sibling of a parent: MRCAs are the grandparents, length 1 + 2 = 3 for full relatives, minus 1)
    assert deg("d_deg", "s1", "s2") == 1 and deg("d_deg", "s1", "h") == 2
    assert deg("d_deg", "a", "s1") == 1
    assert deg("d_deg", "s2", "o") == 2
    assert deg("d_deg", "u", "a") == math.inf
    # the kinship form agrees in these well-behaved cases and is the other definition
    for x, y in (("s1", "s2"), ("s1", "h"), ("a", "s1"), ("s2", "o")):
        assert deg("d_deg_kinship", x, y) == pytest.approx(deg("d_deg", x, y))
