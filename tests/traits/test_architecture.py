"""Tests of traits/architecture.py and the component specs: names, validation, declaration order,
correlated sets, and JSON round trips."""

import json

import numpy as np
import pytest

from popstatgensim.core import SpecError
from popstatgensim.traits import (
    Additive,
    Architecture,
    Causal,
    Component,
    Covariate,
    Dominance,
    Field,
    Group,
    Interaction,
    Noise,
    ParentalGenetic,
    Threshold,
    Trait,
    Transmission,
)


def full_architecture() -> Architecture:
    """Every component kind and option that has a JSON form."""
    arch = Architecture()
    arch.trait(
        "edu",
        Additive(var=0.4, n_causal=200, alpha=-0.5, dist="laplace", maf_min=0.01),
        Dominance(var=0.02, n_causal=0.1, calibrate="none", dist="equal_symmetric", polymorphic_only=False),
        ParentalGenetic(var=0.05, dist="laplace"),
        ParentalGenetic(var=0.01, parent="mother", sites=np.array([1, 5, 9, 40]), calibrate="realized"),
        Transmission(source="edu", coef=0.15),
        Transmission(source="income.additive", coef=0.1, relation="mother", name="VT_inc"),
        Group(by="sibship", var=0.10),
        Group(by="deme", var=0.05, corr_with="edu.additive", r=0.3, pin=True),
        Field(var=0.02, scale=1.5, n_features=64),
        Field(var=0.01, scale=3.0, on=("x", "y")),
        Covariate(attr="sex", coef=0.2, standardize=True),
        Interaction(a="edu.additive", b="edu.group_sibship", coef=0.05),
        Noise(var=0.30),
        link=Threshold(prevalence=0.2),
    )
    arch.trait(
        "income",
        Additive(var=0.2, dist=("mixture", [0.9, 0.1], [1.0, 10.0])),
        Additive(var=0.1, name="A_ann", sites=np.arange(300) % 3 == 0, alpha=0.0,
                 dist=("mixture", [0.9, 0.1], [1.0, 10.0])),
        Additive(effects=np.r_[0.0, 0.5, 0.0, -0.25, np.zeros(296)], name="A_fixed"),
        Causal(source="edu.liability", coef=0.3),
        Noise(var=0.6, pin=True),
    )
    arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
    arch.correlate("income.additive", "income.A_ann", r=-0.2)
    return arch


# --- names and component specs -------------------------------------------------------------------


def test_default_names():
    assert Additive(var=1).name == "additive"
    assert Dominance(var=1).name == "dominance"
    assert ParentalGenetic(var=1).name == "parental_genetic"
    assert ParentalGenetic(var=1, parent="mother").name == "parental_genetic_mother"
    assert Transmission(source="edu", coef=1).name == "transmission"
    assert Transmission(source="edu", coef=1, relation="father").name == "transmission_father"
    assert Group(by="sibship", var=1).name == "group_sibship"
    assert Causal(source="edu.additive", coef=1).name == "causal_edu_additive"
    assert Covariate(attr="sex", coef=1).name == "covariate_sex"
    assert Interaction(a="edu.additive", b="edu.noise", coef=1).name == "edu_additive_x_edu_noise"
    assert Field(var=1, scale=1).name == "field"
    assert Field(var=1, scale=1, on=("x", "y")).name == "field_x_y"
    assert Noise(var=1).name == "noise"
    assert Additive(var=1, name="A2").name == "A2"


def test_replace_keeps_defaulted_names_in_step():
    g = Group(by="sibship", var=1)
    assert g.replace(by="deme").name == "group_deme"
    named = Group(by="sibship", var=1, name="shared")
    assert named.replace(by="deme").name == "shared"


@pytest.mark.parametrize("bad", [
    lambda: Additive(var=-1),
    lambda: Additive(),                                          # var required without effects
    lambda: Additive(var=1, n_causal=0),
    lambda: Additive(var=1, n_causal=1.5),
    lambda: Additive(var=1, n_causal=True),
    lambda: Additive(var=1, dist="cauchy"),
    lambda: Additive(var=1, dist=("mixture", [0.5, 0.4], [1, 2])),
    lambda: Additive(var=1, maf_min=0.5),
    lambda: Additive(var=1, sites=np.array([1, 1])),
    lambda: Additive(var=1, effects=np.ones(3), n_causal=2),
    lambda: Additive(var=1, effects=np.ones(3), calibrate="none"),
    lambda: Additive(effects=np.ones(3), pin=True),
    lambda: Additive(var=1, name="a.b"),
    lambda: Additive(var=1, name="liability"),
    lambda: Group(by="sibship", var=1, r=0.5),                   # r without corr_with
    lambda: Group(by="deme", var=1, corr_with="x", r=2.0),
    lambda: Field(var=1, scale=0),
    lambda: Field(var=1, scale=1, on=("deme", "x")),
    lambda: Transmission(source="a.b.c", coef=1),
    lambda: Transmission(source="edu", coef=1, relation="mother", reduce="sum"),
    lambda: Threshold(prevalence=1.0),
])
def test_invalid_specs_raise(bad):
    with pytest.raises(SpecError):
        bad()


def test_n_causal_count_versus_fraction():
    assert Additive(var=1, n_causal=1).n_causal == 1               # one site
    assert isinstance(Additive(var=1, n_causal=1.0).n_causal, float)  # all candidates
    assert Additive(var=1, n_causal=1e3).n_causal == 1000          # manifests may write 1e3
    a = Additive(var=1, n_causal=0.25)
    assert Component.from_dict(json.loads(json.dumps(a.to_dict()))) == a


def test_trait_rejects_duplicate_component_names():
    with pytest.raises(SpecError, match="two components named 'additive'"):
        Trait(name="t", components=(Additive(var=1), Additive(var=2)))


# --- declaration order --------------------------------------------------------------------------


def test_reading_a_later_trait_in_the_same_generation_is_an_error():
    arch = Architecture()
    with pytest.raises(SpecError, match="Declaration order is evaluation order"):
        arch.trait("edu", Causal(source="income", coef=0.3), Noise(var=1))
    assert arch.traits == ()                                       # nothing was added


def test_reading_a_later_component_of_the_same_trait_is_an_error():
    arch = Architecture()
    with pytest.raises(SpecError, match="reads 'edu.additive', which is declared after it"):
        arch.trait("edu", Interaction(a="edu.additive", b="edu.noise", coef=1), Additive(var=1), Noise(var=1))
    with pytest.raises(SpecError, match="own observed value"):
        arch.trait("edu", Additive(var=1), Causal(source="edu", coef=1))
    with pytest.raises(SpecError, match="declared after it"):
        arch.trait("edu", Group(by="deme", var=1, corr_with="edu.additive", r=0.2), Additive(var=1))


def test_order_error_names_the_offending_trait():
    arch = Architecture(traits=[Trait(name="a", components=(Noise(var=1),))])
    with pytest.raises(SpecError, match="belongs to trait 'b', declared after 'c'"):
        Architecture(traits=[Trait(name="c", components=(Causal(source="b", coef=1),)),
                             Trait(name="b", components=(Noise(var=1),))])
    with pytest.raises(SpecError, match="'zzz', which is not a trait declared before 'x'"):
        arch.trait("x", Causal(source="zzz", coef=1))
    with pytest.raises(SpecError, match="has no component 'B'"):
        arch.trait("x", Causal(source="a.B", coef=1))


def test_transmission_may_read_any_trait():
    arch = Architecture()
    arch.trait("edu", Additive(var=1), Transmission(source="edu", coef=0.2),     # its own y
               Transmission(source="income.additive", coef=0.1, name="VT2"), Noise(var=1))  # a later trait
    with pytest.raises(SpecError, match="no trait 'income'"):
        Architecture.from_dict(arch.to_dict())                     # strict: income missing
    arch.trait("income", Additive(var=1), Causal(source="edu", coef=0.5))
    assert Architecture.from_dict(arch.to_dict()) == arch          # now complete
    with pytest.raises(SpecError, match="has no component 'Q'"):
        arch.trait("other", Transmission(source="income.Q", coef=1))


def test_linked_trait_exposes_its_liability():
    arch = Architecture()
    arch.trait("d", Additive(var=1), Noise(var=1), link=Threshold(prevalence=0.1))
    arch.trait("e", Causal(source="d.liability", coef=1), Causal(source="d", coef=1, name="c2"))
    with pytest.raises(SpecError, match="has no component 'liability'"):
        arch.trait("f", Causal(source="e.liability", coef=1))


def test_duplicate_trait():
    arch = Architecture().trait("a", Noise(var=1))
    with pytest.raises(SpecError, match="declared twice"):
        arch.trait("a", Noise(var=1))


# --- correlations ---------------------------------------------------------------------------------


def two_traits():
    arch = Architecture()
    arch.trait("t1", Additive(var=1, n_causal=50), ParentalGenetic(var=0.2), Noise(var=1))
    arch.trait("t2", Additive(var=1), Dominance(var=0.1), Noise(var=1))
    return arch


def test_correlated_sets_and_selection_inheritance():
    arch = two_traits()
    arch.correlate("t1.additive", "t1.parental_genetic", r=0.5)
    arch.correlate("t1.additive", "t2.additive", r=0.3)
    sets = arch.correlated_sets()
    assert [s.members for s in sets] == [("t1.additive", "t1.parental_genetic", "t2.additive"), ("t2.dominance",)]
    big = sets[0]
    assert big.n_causal == 50                                      # inherited by parental_genetic and t2.additive
    assert big.stream == "effects:t1.additive+t1.parental_genetic+t2.additive"
    np.testing.assert_array_equal(big.corr, [[1, .5, .3], [.5, 1, 0], [.3, 0, 1]])


def test_conflicting_selection_is_an_error():
    arch = Architecture()
    arch.trait("t", Additive(var=1, n_causal=50), Additive(var=1, n_causal=60, name="B"))
    with pytest.raises(SpecError, match="share one causal set, but t.additive has n_causal=50 and t.B has n_causal=60"):
        arch.correlate("t.additive", "t.B", r=0.2)
    arch2 = Architecture()
    arch2.trait("t", Additive(var=1, sites=np.array([1, 2, 3])),
                Additive(var=1, sites=np.array([3, 2, 1]), name="B"),   # same set, other order
                Additive(var=1, sites=np.array([1, 2]), name="C"))
    arch2.correlate("t.additive", "t.B", r=0.2)
    with pytest.raises(SpecError, match="sites="):
        arch2.correlate("t.additive", "t.C", r=0.2)


def test_correlation_rules():
    arch = two_traits()
    with pytest.raises(SpecError, match="not a genetic component"):
        arch.correlate("t1.additive", "t1.noise", r=0.1)
    with pytest.raises(SpecError, match="not a component"):
        arch.correlate("t1.additive", "t1.X", r=0.1)
    with pytest.raises(SpecError, match="with itself"):
        arch.correlate("t1.additive", "t1.additive", r=0.1)
    with pytest.raises(SpecError, match="r must be in"):
        arch.correlate("t1.additive", "t2.additive", r=1.5)
    arch.correlate("t1.additive", "t2.additive", r=0.1)
    with pytest.raises(SpecError, match="already correlated"):
        arch.correlate("t2.additive", "t1.additive", r=0.2)
    with pytest.raises(SpecError, match="need the same dist"):
        other = Architecture().trait("t", Additive(var=1), Additive(var=1, dist="laplace", name="B"))
        other.correlate("t.additive", "t.B", r=0.2)
    with pytest.raises(SpecError, match="no spread"):
        other = Architecture().trait("t", Additive(var=1, dist="equal"), Additive(var=1, dist="equal", name="B"))
        other.correlate("t.additive", "t.B", r=0.2)
    with pytest.raises(SpecError, match="explicit effects"):
        other = Architecture().trait("t", Additive(var=1), Additive(effects=np.ones(4), name="B"))
        other.correlate("t.additive", "t.B", r=0.2)


def three(r_ab, r_bc, r_ac):
    arch = Architecture().trait("t", Additive(var=1), Additive(var=1, name="B"), Additive(var=1, name="C"))
    return arch.correlate("t.additive", "t.B", r=r_ab).correlate("t.B", "t.C", r=r_bc).correlate("t.additive", "t.C", r=r_ac)


def test_non_psd_correlation_raises():
    # pair by pair, A-B and B-C at 0.9 with A-C still 0 is not PSD; the builder lets it pass
    ok = three(0.9, 0.9, 0.85)
    assert Architecture.from_dict(ok.to_dict()) == ok
    bad = three(0.9, 0.9, -0.9)
    with pytest.raises(SpecError, match="not positive semi-definite"):
        Architecture.from_dict(bad.to_dict())
    with pytest.raises(SpecError, match="not positive semi-definite"):
        Architecture(traits=bad.traits, correlations=bad.correlations)
    half = Architecture().trait("t", Additive(var=1), Additive(var=1, name="B"), Additive(var=1, name="C"))
    half.correlate("t.additive", "t.B", r=0.9).correlate("t.B", "t.C", r=0.9)   # A-C not given counts as 0
    with pytest.raises(SpecError, match="pairs not given are 0"):
        Architecture.from_dict(half.to_dict())


def test_failed_builder_call_leaves_the_architecture_unchanged():
    arch = two_traits()
    before = arch.to_dict()
    with pytest.raises(SpecError):
        arch.correlate("t1.additive", "t1.noise", r=0.1)
    with pytest.raises(SpecError):
        arch.trait("t3", Causal(source="t4", coef=1))
    assert arch.to_dict() == before


# --- round trip -----------------------------------------------------------------------------------


def _plain(x):
    if isinstance(x, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in x.items())
    if isinstance(x, list):
        return all(map(_plain, x))
    return x is None or type(x) in (bool, int, float, str)


def test_full_architecture_round_trip():
    arch = full_architecture()
    d = arch.to_dict()
    assert _plain(d)
    back = Architecture.from_dict(json.loads(json.dumps(d)))
    assert back == arch
    assert back.to_dict() == d
    assert back.labels() == arch.labels()
    assert [s.members for s in back.correlated_sets()] == [s.members for s in arch.correlated_sets()]


def test_architecture_lookup_and_unhashable():
    arch = full_architecture()
    assert arch.trait_names == ["edu", "income"]
    assert arch["income"].component("A_ann").alpha == 0.0
    assert arch.component("edu.VT_inc").relation == "mother"
    with pytest.raises(KeyError):
        arch["nope"]
    with pytest.raises(TypeError):
        hash(arch)


def test_round_tripped_architecture_realizes_identically():
    from helpers.hand_population import hand_population

    pop = hand_population(n0=100, n_sites=300, generations=1, seed=2)
    arch = full_architecture()
    back = Architecture.from_dict(json.loads(json.dumps(arch.to_dict())))
    coords = np.array([[0.0, 0.0]])
    r1 = arch.realize(pop.map, pop.founders, pop.streams, coords=coords)
    r2 = back.realize(pop.map, pop.founders, pop.streams, coords=coords)
    assert r1.genetic_labels == r2.genetic_labels
    for lab in r1.genetic_labels:
        assert all(np.array_equal(x, y) for x, y in zip(r1.effects(lab), r2.effects(lab)))
    for lab, feat in r1._fields.items():
        assert all(np.array_equal(feat[k], r2._fields[lab][k]) for k in feat)
    # realizing copies the spec: building on the architecture later does not change it
    arch.trait("later", Noise(var=1))
    assert r1.spec.trait_names == ["edu", "income"]
