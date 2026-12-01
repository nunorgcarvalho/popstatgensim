"""Pedigree quantities in exact pedigree mode: the writeup's figure pedigrees give the values
in their captions (inventory R6, R7, R26, R27, R28), through the quantity API."""

from __future__ import annotations

import math

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.population.pedigree import Pedigree
from popstatgensim.population.relations import RELATION_SETS, enumerate_relation

from population.figure_pedigrees import (DOUBLE_HALF_COUSINS, FIGURES, FRACTIONAL_DEGREE,
                                         IBD_COUSINS, PATH_EXAMPLE, STEP_SIB)

PAIR_VARIABLES = ("d_mu", "d_lin", "d_deg", "d_deg_kinship", "n_mrca", "t_hat", "cpath_length",
                  "max_mrcas_violated", "unrelated_mates_violated", "n_cpaths", "Theta_hat_cpaths",
                  "Theta_hat_mm", "Theta_hat_mp", "Theta_hat_pm", "Theta_hat_pp")


def _pair_value(ped, var, x, y, **opts):
    """``var`` of the pair (x, y): the mean over all_pairs of a two-member cohort."""
    extra = "".join(f", {k}={v}" for k, v in opts.items())
    m = Q.measure(ped, f"mean({var}; pairs=all_pairs{extra})", ped.index([x, y]))
    assert m.n_units == 1 and m.se == 0 and m.se_method == "exact"
    return m.value


def test_registered_names():
    for name in PAIR_VARIABLES:
        v = Q.VARIABLES[name]
        assert v.unit == "pair" and v.exact and "pedigree" in v.needs and v.doc
    assert "max_mrcas_violations" in Q.FUNCTIONS
    assert "all_pairs" not in RELATION_SETS["named"]


def test_step_sib_caption():
    """R6, fig:step-sib: d_mu = 0, 1, 2, 3 among the parents; infinite among the offspring."""
    ped = Pedigree.from_spec(STEP_SIB)
    assert _pair_value(ped, "d_mu", "A", "B") == 1
    assert _pair_value(ped, "d_mu", "A", "C") == _pair_value(ped, "d_mu", "B", "D") == 2
    assert _pair_value(ped, "d_mu", "A", "D") == 3
    assert Q.measure(ped, "mean(d_mu; pairs=self)", ped.index(list("ABCD"))).value == 0
    off = Q.measure(ped, "count(; pairs=all_pairs, where=d_mu < 1000)", ped.index(list("EFG")))
    assert off.value == 0 and off.n_units == 0              # no pair is finite: a defined count of 0
    assert Q.measure(ped, "mean(d_mu; pairs=all_pairs)", ped.index(list("EFG"))).value == math.inf
    by = Q.measure(ped, "count(; pairs=all_pairs, by=d_mu)", ped.index(list("ABCD")))
    assert by.index == {"name": "d_mu", "labels": [1, 2, 3]} and by.value == [3, 2, 1]


def test_path_example_caption():
    """R7, fig:path-example: (i, j) is joined by the two-chain path of the caption."""
    ped = Pedigree.from_spec(PATH_EXAMPLE)
    sig = "path(6, 2, [[2, 0], [3, 2]], source, sink)"
    m = Q.measure(ped, f"count(; pairs={sig}, members=both)", ped.index(["i", "j"]))
    assert m.value == 1 and m.se_method == "exact"
    # the same path reaches j from C's other parent M as well
    pairs = enumerate_relation(ped, ped.paths(ped.index("i"), ped.index("j"), max_depth=3,
                                              max_mating=3, max_chains=2)[0].signature)
    assert {ped.label(tuple(p)) for p in pairs} == {("i", "j"), ("M", "j")}
    # chain mating distances, lineal distances of the probands to the chains' ends
    assert _pair_value(ped, "d_mu", "D", "F") == 2
    assert _pair_value(ped, "d_mu", "Q", "L") == 3
    assert _pair_value(ped, "d_lin", "i", "D") == 2
    assert _pair_value(ped, "d_lin", "Q", "F") == 3
    assert _pair_value(ped, "d_lin", "L", "j") == 1
    assert _pair_value(ped, "d_lin", "i", "j") == math.inf


def test_ibd_cousins_caption():
    """R26, fig:ibd-cousins: four possible coalescence paths of length 4; Theta = 1/16."""
    ped = Pedigree.from_spec(IBD_COUSINS)
    v = {name: _pair_value(ped, name, "i", "j") for name in PAIR_VARIABLES}
    assert v["n_cpaths"] == 4 and v["cpath_length"] == 4
    assert v["Theta_hat_cpaths"] == pytest.approx(1 / 16)
    assert _pair_value(ped, "Theta_hat", "i", "j") == pytest.approx(1 / 16)
    assert (v["Theta_hat_mm"], v["Theta_hat_mp"], v["Theta_hat_pm"]) == (0, 0, 0)
    assert v["Theta_hat_pp"] == pytest.approx(1 / 4)
    assert v["n_mrca"] == 2 and v["t_hat"] == 0 and v["max_mrcas_violated"] == 0
    assert v["d_deg"] == pytest.approx(3)       # first cousins: |C| - 1
    # R24: Theta = |C| 2^-|Cpath| / 4 for this well-behaved pair
    assert v["Theta_hat_cpaths"] == pytest.approx(v["n_cpaths"] * 2.0 ** -v["cpath_length"] / 4)


def test_double_half_cousins_caption():
    """R28, fig:double-half-cousins: mates unrelated, two common ancestors (who are the MRCAs),
    and the pair violates Max-MRCAs (no ancestor of i or j is a child of both)."""
    ped = Pedigree.from_spec(DOUBLE_HALF_COUSINS)
    assert Q.measure(ped, "sum(Theta_hat; pairs=mates)", np.arange(ped.n)).value == 0
    assert Q.measure(ped, "count(; pairs=mates)", np.arange(ped.n)).value == 7
    assert _pair_value(ped, "n_mrca", "i", "j") == 2
    assert _pair_value(ped, "max_mrcas_violated", "i", "j") == 1
    out = Q.measure(ped, "max_mrcas_violations", ped.index(["i", "j"]))
    got = dict(zip(out.index["labels"], out.value))
    assert got == {"n_pairs": 1, "n_violated": 1, "fraction": 1, "more_than_two": 0,
                   "no_shared_child": 1, "stray_ancestor": 0}
    assert out.se_method == "exact"


def test_fractional_degree_caption():
    """R27, fig:fractional-degree: Theta = 3/16 and d_deg = -log2(3/8) ~ 1.42."""
    ped = Pedigree.from_spec(FRACTIONAL_DEGREE)
    assert _pair_value(ped, "Theta_hat", "i", "j") == pytest.approx(3 / 16)
    assert _pair_value(ped, "Theta_hat_cpaths", "i", "j") == pytest.approx(3 / 16)
    # outside a well-behaved pedigree the two definitions of the degree differ: the kinship form
    # (eq:degree-kinship) is fractional, the coalescence-path form (eq:genetic-degree) is the
    # path length through the one MRCA
    d = _pair_value(ped, "d_deg_kinship", "i", "j")
    assert d == pytest.approx(-math.log2(3 / 8)) and round(d, 2) == 1.42
    assert _pair_value(ped, "d_deg", "i", "j") == 2
    assert _pair_value(ped, "n_mrca", "i", "j") == 1
    assert _pair_value(ped, "max_mrcas_violated", "i", "j") == 1
    assert Q.measure(ped, "sum(Theta_hat; pairs=mates)", np.arange(ped.n)).value == 0      # unrelated mates
    out = Q.measure(ped, "max_mrcas_violations", ped.index(["i", "j"]))
    assert dict(zip(out.index["labels"], out.value))["stray_ancestor"] == 1


def test_base_generation_option():
    ped = Pedigree.from_spec(FRACTIONAL_DEGREE)
    assert _pair_value(ped, "n_cpaths", "i", "j", base_generation=1) == 2
    assert _pair_value(ped, "Theta_hat_cpaths", "i", "j", base_generation=1) == pytest.approx(1 / 8)
    assert _pair_value(ped, "max_mrcas_violated", "i", "j", base_generation=1) == 0
    assert _pair_value(ped, "d_deg", "i", "j", base_generation=1) == pytest.approx(2)
    ped = Pedigree.from_spec(IBD_COUSINS)
    assert _pair_value(ped, "t_hat", "i", "j", base_generation=1) == -math.inf
    assert _pair_value(ped, "cpath_length", "i", "j", base_generation=1) == math.inf


@pytest.mark.parametrize("name", sorted(FIGURES))
def test_cpath_sum_equals_kinship_on_figures(name):
    """eq:kinship-cpaths on every pair of every figure pedigree."""
    ped = Pedigree.from_spec(FIGURES[name])
    m = Q.measure(ped, "mean(abs(Theta_hat_cpaths - Theta_hat); pairs=all_pairs)", np.arange(ped.n))
    assert m.value == pytest.approx(0, abs=1e-15)
    s = Q.measure(ped, "mean(abs(Theta_hat_cpaths - Theta_hat); pairs=self)", np.arange(ped.n))
    assert s.value == pytest.approx(0, abs=1e-15)


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=50), psg.Noise(var=0.5))
    mating = psg.Mating(partners=psg.Partners(q=[1.0, 0.5]), offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.uniform(100, n_chrom=2, morgans=2.0),
                          founders=psg.founders.Independent(n=300), traits=arch, mating=mating,
                          seed=5).run(2)


def test_on_a_simulated_population(pop):
    """The variables serve populations too; on the children of the founders, named relations
    take their textbook values."""
    cohort = pop.cohort(generations=[1])

    def mean(var, rel, **kw):
        extra = "".join(f", {k}={v}" for k, v in kw.items())
        return Q.measure(pop, f"mean({var}; pairs={rel}{extra})", cohort).value

    assert mean("d_mu", "mates") == 1
    assert mean("d_lin", "parent_offspring", members="anchored") == 1
    assert mean("n_mrca", "full_siblings", base_generation=0) == 2
    assert mean("d_deg", "full_siblings", base_generation=0) == pytest.approx(1)
    assert mean("cpath_length", "full_siblings", base_generation=0) == 2
    assert mean("n_cpaths", "full_siblings", base_generation=0) == 4
    assert mean("Theta_hat_mm", "maternal_half_siblings", base_generation=0) == \
        pytest.approx(0.5)
    out = Q.measure(pop, "max_mrcas_violations(; pairs=full_siblings, base_generation=0)", cohort)
    assert dict(zip(out.index["labels"], out.value))["n_violated"] == 0


def test_all_pairs_relation():
    ped = Pedigree.from_spec(STEP_SIB)
    pairs = enumerate_relation(ped, "all_pairs", ped.index(list("ABC")))
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert enumerate_relation(ped, "all_pairs").shape == (21, 2)
    import popstatgensim.population.relations as rel

    big = Pedigree(np.full(rel.ALL_PAIRS_LIMIT + 1, -1), np.full(rel.ALL_PAIRS_LIMIT + 1, -1),
                   np.zeros(rel.ALL_PAIRS_LIMIT + 1))
    with pytest.raises(ValueError, match="all_pairs"):
        enumerate_relation(big, "all_pairs")


def test_max_mrcas_violations_takes_one_relation():
    ped = Pedigree.from_spec(STEP_SIB)
    with pytest.raises(ValueError, match="one relation"):
        Q.measure(ped, "max_mrcas_violations(; pairs=nuclear_family)", np.arange(ped.n))

