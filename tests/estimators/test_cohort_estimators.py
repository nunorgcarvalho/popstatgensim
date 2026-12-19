"""greml(cohort, trait, components=...) and he(cohort, ...): matrices, phenotypes and truth."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available

import popstatgensim as psg
from popstatgensim.cohort import GRM
from popstatgensim.estimators import greml, he
from popstatgensim.estimators._cohort import cohort_inputs, cohort_truth


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=300), psg.Noise(var=0.5))
    arch.trait("z", psg.Additive(var=0.4, n_causal=300), psg.ParentalGenetic(var=0.2, n_causal=300),
               psg.Noise(var=0.4))
    arch.trait("v", psg.Additive(var=0.4, n_causal=100), psg.Transmission(source="v", coef=0.2),
               psg.Noise(var=0.4))
    arch.trait("d", psg.Additive(var=0.4, n_causal=100), psg.Noise(var=0.6),
               link=psg.Threshold(prevalence=0.2))
    return psg.Population(genome=psg.GenomeMap.uniform(1500, n_chrom=3, morgans=3.0),
                          founders=psg.founders.Independent(n=300), traits=arch, seed=4).run(2)


def test_inputs_build_each_component(pop):
    c = pop.cohort(generations=[-2, -1])
    used, y, grms, X, comps, msgs, _ = cohort_inputs(c, "y", ("snp", "ibd", "pedigree"), "sex")
    assert used is c and comps == ("snp", "ibd", "pedigree") and msgs == []
    np.testing.assert_array_equal(y, c.phenotype("y"))
    assert [g.label for g in grms] == ["snp", "ibd", "pedigree"]
    assert all(isinstance(g, GRM) and np.array_equal(g.individuals, c.idx) for g in grms)
    np.testing.assert_array_equal(grms[0].K, c.grm().K)
    np.testing.assert_allclose(grms[1].K, 2 * c.ibd_kinship().toarray())
    np.testing.assert_allclose(grms[2].K, 2 * c.pedigree_kinship().toarray())
    np.testing.assert_array_equal(X[:, 0], c.attr("sex"))
    whole = pop.cohort(generations=[0, 1])
    used, y, grms, _, _, msgs, _ = cohort_inputs(whole, "z.additive", "rdr")
    assert used.generations == [1] and [g.label for g in grms] == ["o", "p", "op"]
    assert "300 of 600 members lack parents" in msgs[0]
    np.testing.assert_array_equal(y, used.phenotype("z", "additive"))
    for bad in ((), ("snp", "snp"), ("gcta",)):
        with pytest.raises(ValueError):
            cohort_inputs(c, "y", bad)
    with pytest.raises(TypeError):
        cohort_inputs(c, 3, "snp")


def test_truth_rules(pop):
    c = pop.cohort()
    T = c.truth()
    h2 = T.var_A["y"] / T.var_y["y"]
    assert cohort_truth(c, "y", ("snp",), ["snp"]) == {"h2": h2, "var[snp]": T.var_A["y"], "h2[snp]": h2}
    assert cohort_truth(c, "y", ("snp", "ibd"), ["snp", "ibd"]) == {"h2": h2}
    assert cohort_truth(c, "d", ("snp",), ["snp"]) is None              # liability scale
    assert cohort_truth(c, "y.additive", ("snp",), ["snp"]) is None
    assert cohort_truth(c, "y", ("rdr", "snp"), ["o", "p", "op", "snp"]) is None
    z = cohort_truth(c, "z", ("rdr",), ["o", "p", "op"])
    vy = T.var_y["z"]
    assert z["var[o]"] == pytest.approx(T.var_A["z"])
    assert z["var[p]"] == pytest.approx(T.var["z.parental_genetic"])
    assert z["var[op]"] == pytest.approx(2 * T.covariance("z.g", "z.parental_genetic"))
    assert z["h2[p]"] == pytest.approx(z["var[p]"] / vy)
    # the totals of the RDR fit (falconer.rdr.fit): direct = var[o]; non-direct = var[p] + var[op]
    # when nothing else is non-direct
    assert z["v_direct"] == z["var[o]"] and z["h2_direct"] == z["h2[o]"]
    assert z["v_nondirect"] == pytest.approx(z["var[p]"] + z["var[op]"])
    assert z["h2_nondirect"] == pytest.approx(z["v_nondirect"] / vy)
    y = cohort_truth(c, "y", ("rdr",), ["o", "p", "op"])
    assert y["var[p]"] == 0.0 and y["var[op]"] == 0.0 and y["v_nondirect"] == 0.0
    assert set(cohort_truth(c, "v", ("rdr",), ["o", "p", "op"])) == {"var[o]", "h2[o]",
                                                                     "v_direct", "h2_direct"}


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_he_on_a_cohort_matches_the_array_call(pop):
    c = pop.cohort()
    a = he(c, "y", covariates="sex")
    b = he(c.phenotype("y"), c.grm(), covariates=c.design("sex"))
    for k in b.params:
        assert a.params[k] == pytest.approx(b.params[k])
    assert a.truth["h2[snp]"] == pytest.approx(c.truth().h2["y"])
    assert a.diagnostics["trait"] == "y" and a.diagnostics["components"] == ["snp"]
    assert "relationship_matrices" in a.timing
    assert he(c, "y", truth=False).truth is None
    assert he(c, "y", truth={"h2": 0.5}).truth == {"h2": 0.5}
    with pytest.raises(TypeError, match="cohort"):
        he(c.phenotype("y"), c.grm(), components=("snp",))


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_greml_on_a_cohort_matches_the_array_call(pop):
    c = pop.cohort()
    a = greml(c, "y", components=("snp",), covariates="sex")
    b = greml(c.phenotype("y"), [c.grm()], covariates=c.design("sex"))
    for k in b.params:
        assert a.params[k] == pytest.approx(b.params[k], rel=1e-8)
    assert set(a.truth) == {"h2", "var[snp]", "h2[snp]"}
    r = greml(pop.cohort(generations=[0, 1]), "z", components="rdr")
    assert {"var[o]", "var[p]", "var[op]", "var_e"} <= set(r.params)
    assert r.messages[0].startswith("rdr:") and r.diagnostics["n_used_cohort"] == 300
    with pytest.raises(TypeError, match="cohort"):
        greml(c.phenotype("y"), c.grm(), components=("snp",))


def test_pedigree_depth_bounds_the_ancestry_traced():
    from popstatgensim.estimators._cohort import pedigree_base

    pop = psg.Population(genome=psg.GenomeMap.uniform(200), founders=psg.founders.Independent(n=60),
                         traits=None, seed=2).run(6)
    c = pop.cohort()
    # audit batch 5, #27: depth d traces d generations (generation 6 cohort: depth 1 stops at
    # the parents in generation 5, so they are the base)
    assert pedigree_base(c, 1) == 5 and pedigree_base(c, 3) == 3 and pedigree_base(c, 5) == 1
    assert pedigree_base(c, 6) is None and pedigree_base(c, 7) is None
    with pytest.raises(ValueError, match="depth"):
        pedigree_base(c, 0)
    pop.add_trait("y", psg.Additive(var=0.5, n_causal=50), psg.Noise(var=0.5))
    _, _, (shallow,), _, _, _, _ = cohort_inputs(c, "y", "pedigree")
    _, _, (deep,), _, _, _, _ = cohort_inputs(c, "y", "pedigree", depth=6)
    np.testing.assert_allclose(shallow.K, 2 * c.pedigree_kinship(base_generation=3).toarray())
    np.testing.assert_allclose(deep.K, 2 * c.pedigree_kinship().toarray())
    assert np.count_nonzero(shallow.K) < np.count_nonzero(deep.K)    # deeper ties set to zero
    fs = c.pairs("full_siblings")
    np.testing.assert_allclose(shallow.K[fs[:, 0], fs[:, 1]], deep.K[fs[:, 0], fs[:, 1]], atol=0.05)
    r = he(c, "y", components="pedigree", depth=2)
    assert r.diagnostics["pedigree_depth"] == 2 and "pedigree_depth" not in he(c, "y").diagnostics
    with pytest.raises(TypeError, match="depth"):
        he(c.phenotype("y"), c.grm(), depth=2)


def test_rdr_truth_leaves_out_parental_terms_reached_through_causal():
    """Audit batch 5, #28: a trait whose parental effects come in through a Causal component
    (another trait's ParentalGenetic) has no p and op truth (it reported 0 for both)."""
    from popstatgensim.estimators._cohort import cohort_truth

    arch = psg.Architecture()
    arch.trait("u", psg.Additive(var=0.3, n_causal=50), psg.ParentalGenetic(var=0.3, n_causal=50),
               psg.Noise(var=0.4))
    arch.trait("z", psg.Additive(var=0.3, n_causal=50), psg.Causal(source="u", coef=1.0),
               psg.Noise(var=0.4))
    pop = psg.Population(genome=psg.GenomeMap.uniform(300), founders=psg.founders.Independent(n=200),
                         traits=arch, seed=3).run(2)
    c = pop.cohort(generations=[-1])
    t = cohort_truth(c, "z", ("rdr",), ["o", "p", "op"])
    assert "var[o]" in t and "var[p]" not in t and "var[op]" not in t
    u = cohort_truth(c, "u", ("rdr",), ["o", "p", "op"])
    assert u["var[p]"] > 0
