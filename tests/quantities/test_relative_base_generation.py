"""A base generation relative to the latest generation (``base_generation=latest-k``): the
writeup's "recent" ancestry counted back from the youngest generation, whatever the number of
generations simulated (D-0050). It means the same as the absolute generation ``latest - k`` for
every reader of ``base_generation``: the pedigree methods, the pedigree variables, the
registered ``max_mrcas_violations`` and the kinship."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.population.pedigree import (Pedigree, canonical_base_generation,
                                               resolve_base_generation)
from popstatgensim.quantities.evaluate import reads
from popstatgensim.quantities.grammar import format as qformat
from popstatgensim.quantities.grammar import parse

from population.figure_pedigrees import FRACTIONAL_DEGREE
from quantities.test_unrelated_mates_violated import PAIRS, RELATED_COUPLE

PAIR_VARS = ("max_mrcas_violated", "unrelated_mates_violated", "n_mrca", "t_hat", "cpath_length",
             "d_deg", "n_cpaths", "Theta_hat", "Theta_hat_cpaths", "Theta_hat_mm")


def test_canonical_and_resolved_forms():
    assert canonical_base_generation(None) is None
    assert canonical_base_generation(3) == 3 and canonical_base_generation(np.int64(2)) == 2
    assert canonical_base_generation("latest - 3") == "latest-3"
    assert canonical_base_generation("latest-0") == canonical_base_generation("latest") == "latest"
    assert canonical_base_generation("2") == 2
    for bad in ("latest+1", "earliest", "latest-x", True, 1.5):
        with pytest.raises(ValueError):
            canonical_base_generation(bad)
    assert resolve_base_generation("latest-3", 12) == 9
    assert resolve_base_generation("latest", 4) == 4
    assert resolve_base_generation(1, 12) == 1 and resolve_base_generation(None, 12) is None


def test_the_request_text_writes_it_unquoted():
    text = "mean(max_mrcas_violated; pairs=first_cousins, members=anchored, base_generation=latest-3)"
    assert qformat(text) == text
    assert parse(text)["base_generation"] == "latest-3"
    assert qformat("mean(n_mrca; pairs=all_pairs, base_generation=latest - 3)") == \
        "mean(n_mrca; pairs=all_pairs, base_generation=latest-3)"
    assert qformat("max_mrcas_violations(; pairs=first_cousins, base_generation=latest-3)") == \
        "max_mrcas_violations(; pairs=first_cousins, base_generation=latest-3)"
    # an absolute base keeps its text (and its digests)
    assert qformat("mean(n_mrca; pairs=all_pairs, base_generation=1)") == \
        "mean(n_mrca; pairs=all_pairs, base_generation=1)"
    with pytest.raises(ValueError):
        parse("mean(n_mrca; pairs=all_pairs, base_generation=latest+3)")


def test_pedigree_methods_take_it():
    ped = Pedigree.from_spec(RELATED_COUPLE)
    assert ped.latest_generation == 4
    a, b = (np.array(x) for x in zip(*(ped.index(list(p)) for p in PAIRS.values())))
    for k in range(5):
        rel, ab = f"latest-{k}", 4 - k
        assert ped.unrelated_mates_pairs(a, b, rel)["violated"].tolist() == \
            ped.unrelated_mates_pairs(a, b, ab)["violated"].tolist()
        assert ped.max_mrcas_pairs(a, b, rel)["violated"].tolist() == \
            ped.max_mrcas_pairs(a, b, ab)["violated"].tolist()
        np.testing.assert_array_equal(ped.kinship(a, b, rel), ped.kinship(a, b, ab))
        np.testing.assert_array_equal(ped.inbreeding(np.arange(ped.n), rel),
                                      ped.inbreeding(np.arange(ped.n), ab))
        np.testing.assert_array_equal(ped.kinship_matrix(np.arange(ped.n), rel).toarray(),
                                      ped.kinship_matrix(np.arange(ped.n), ab).toarray())


@pytest.mark.parametrize("var", PAIR_VARS)
def test_pedigree_variables_read_it_as_the_absolute_generation(var):
    ped = Pedigree.from_spec(RELATED_COUPLE)
    for x, y in PAIRS.values():
        ids = ped.index([x, y])
        for k in (1, 2, 3, 4):
            rel = Q.measure(ped, f"mean({var}; pairs=all_pairs, base_generation=latest-{k})", ids)
            ab = Q.measure(ped, f"mean({var}; pairs=all_pairs, base_generation={4 - k})", ids)
            assert rel.value == ab.value or (np.isnan(rel.value) and np.isnan(ab.value)), (var, x, y, k)
            assert rel.quantity["base_generation"] == f"latest-{k}"     # the record keeps the text
            assert rel.provenance["base_generation"] == 4 - k              # and says what it used
            assert "base_generation" not in ab.provenance


def test_unrelated_mates_reading_of_the_decision():
    """The pairs of tests/quantities/test_unrelated_mates_violated.py at latest-3 (= generation 1),
    the base where S1, S2 are founders: no couple in any pair's window is related."""
    ped = Pedigree.from_spec(RELATED_COUPLE)
    for k, (x, y) in PAIRS.items():
        m = Q.measure(ped, "mean(unrelated_mates_violated; pairs=all_pairs, base_generation=latest-3)",
                      ped.index([x, y]))
        assert m.value == 0, k


def test_the_registered_function_takes_it():
    ped = Pedigree.from_spec(FRACTIONAL_DEGREE)
    ids = ped.index(["i", "j"])
    G = ped.latest_generation
    rel = Q.measure(ped, f"max_mrcas_violations(; pairs=all_pairs, base_generation=latest-{G - 1})", ids)
    ab = Q.measure(ped, "max_mrcas_violations(; pairs=all_pairs, base_generation=1)", ids)
    assert rel.value == ab.value and dict(zip(rel.index["labels"], rel.value))["n_violated"] == 0
    assert rel.provenance["base_generation"] == 1


def test_latest_is_the_populations_not_the_cohorts():
    """On a simulated population, ``latest`` is its latest generation even when the cohort is an
    earlier one, and a population run longer moves the base with it."""
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=20), psg.Noise(var=0.5))
    mating = psg.Mating(partners=psg.Partners(q=[1.0, 0.5]), offspring=psg.Offspring.poisson())
    pop = psg.Population(genome=psg.GenomeMap.uniform(50, n_chrom=1, morgans=1.0),
                         founders=psg.founders.Independent(n=200), traits=arch, mating=mating,
                         seed=7).run(3)
    gen = np.asarray(pop.individuals.generation)
    G = int(gen.max())
    for cohort_gen in (G, G - 1):
        cohort = pop.cohort(generations=[cohort_gen])
        for var, rel_name in (("unrelated_mates_violated", "first_cousins"),
                              ("max_mrcas_violated", "first_cousins"), ("Theta_hat", "full_siblings")):
            r = Q.measure(pop, f"mean({var}; pairs={rel_name}, base_generation=latest-2)", cohort)
            a = Q.measure(pop, f"mean({var}; pairs={rel_name}, base_generation={G - 2})", cohort)
            assert r.n_units == a.n_units
            assert r.value == a.value or (r.value is None and a.value is None)
            assert r.provenance["base_generation"] == G - 2


def test_reads_keeps_every_generation_for_a_relative_ibd_base():
    assert reads("mean(Theta; pairs=full_siblings, base_generation=2)")["since"] == 2
    assert reads("mean(Theta; pairs=full_siblings, base_generation=latest-2)")["since"] == 0
