"""Structural predicates: component tags, capabilities, path and named predicates, and a
satisfying and a violating fixture spec for every box whose primary type is structural."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import popstatgensim as psg
from popstatgensim.checks.core.records import Verdict
from popstatgensim.checks.predicates import (CAPABILITY_RULES, PredicateError, evaluate, holds,
                                             named_predicates, phase_views, study_view)
from popstatgensim.core import capability as capmod
from popstatgensim.traits.components import (Additive, Causal, Covariate, Dominance, Field, Group,
                                             Interaction, Noise, ParentalGenetic, Tags, Transmission)

BOXES = json.loads((Path(__file__).parent / "fixtures" / "psgw_v2_structural_predicates.json")
                   .read_text())
BOXES.pop("_comment")

CAPABILITY_BOXES = {"Biallelic", "Discrete-generations", "No-mutation", "Segregation",
                    "No-recent-mutation", "Outbred-founders", "No-convergence"}


# --- fixtures: complete specs in the study form -----------------------------------------------

def comps(*cs):
    return [c.to_dict() for c in cs]


def study(components=None, link=None, mating=None, schedule=None, structure=None,
          genome=None, founders=None, traits=None):
    """A complete-enough study spec; the default satisfies every structural box but Primary-AM."""
    if traits is None:
        traits = {"y": {"components": comps(*(components or [Additive(var=0.5, n_causal=100),
                                                              Noise(var=0.5)])), "link": link}}
    return {
        "schema": "psgs.study/1",
        "population": {
            "genome": genome or {"kind": "unlinked", "n_sites": 200},
            "founders": founders or {"kind": "independent", "n": 500, "afs": ["uniform", 0.05, 0.95]},
            "traits": traits,
            "mating": mating if mating is not None else {"assortment": None},
            "structure": structure,
            "schedule": schedule if schedule is not None else [{"generations": 3}],
        },
        "cohorts": {}, "measurements": [],
    }


def am_study(**kw):
    """Random mating for two generations, then assortment on y at r = 0.4."""
    sched = [{"generations": 2},
             {"generations": 4, "mating": {"assortment": {"on": "y", "r": 0.4}}}]
    return study(schedule=sched, **kw)


def islands(k=2, m=0.0):
    mig = [[1 - m if i == j else m / (k - 1) for j in range(k)] for i in range(k)]
    return {"sizes": [100] * k, "migration": mig}


STRUCTURED = {"kind": "structured", "afs": ["uniform", 0.05, 0.95],
              "tree": {"name": None, "fst": 0.0, "n": 0, "children": [
                  {"name": "deme0", "fst": 0.02, "n": 100, "children": []},
                  {"name": "deme1", "fst": 0.02, "n": 100, "children": []}]}}


def with_phase_mating(mating):
    return study(schedule=[{"generations": 3, "mating": mating}])


# (box, label, spec builder, a path fragment `because` must contain)
VIOLATIONS = [
    ("Additive-phenotype", "threshold link", lambda: study(link={"kind": "threshold", "prevalence": .1}), "traits.y.link"),
    ("Additive-phenotype", "gxe interaction", lambda: study([Additive(var=.4), Noise(var=.5), Interaction(a="y.additive", b="y.noise", coef=.3)]), "components[2]"),
    ("GE-indep-within", "parental genetic", lambda: study([Additive(var=.4), ParentalGenetic(var=.1), Noise(var=.5)]), "components[1]"),
    ("GE-indep-within", "transmission of y", lambda: study([Additive(var=.4), Transmission(source="y", coef=.2), Noise(var=.5)]), "components[1]"),
    ("GE-indep-within", "gxe interaction", lambda: study([Additive(var=.4), Noise(var=.5), Interaction(a="y.additive", b="y.noise", coef=.3)]), "components[2]"),
    ("GE-indep-within", "group loaded on genetics", lambda: study([Additive(var=.4), Group(by="sibship", var=.1, corr_with="y.additive", r=.5), Noise(var=.4)]), "components[1]"),
    ("GE-indep-within", "deme group with structure", lambda: study([Additive(var=.4), Group(by="deme", var=.1), Noise(var=.5)], structure=islands(), founders=STRUCTURED), "components[1]"),
    ("GE-indep-within", "attribute covariate", lambda: study([Additive(var=.4), Covariate(attr="age", coef=1.0), Noise(var=.5)]), "components[1]"),
    ("GE-indep-across", "parental genetic", lambda: study([Additive(var=.4), ParentalGenetic(var=.1), Noise(var=.5)]), "components[1]"),
    ("GE-indep-across", "assortment", am_study, "mating.assortment"),
    ("Env-indep", "family group", lambda: study([Additive(var=.4), Group(by="sibship", var=.1), Noise(var=.5)]), "components[1]"),
    ("Env-indep", "field", lambda: study([Additive(var=.4), Field(var=.1, scale=1.0), Noise(var=.4)]), "components[1]"),
    ("Env-indep", "assortment", am_study, "mating.assortment"),
    ("Additivity", "epistasis", lambda: study([Additive(var=.2, name="A1"), Additive(var=.2, name="A2"), Interaction(a="y.A1", b="y.A2", coef=.3), Noise(var=.5)]), "components[2]"),
    ("Linearity", "dominance", lambda: study([Additive(var=.4), Dominance(var=.1), Noise(var=.5)]), "components[1]"),
    ("Linearity", "epistasis", lambda: study([Additive(var=.2, name="A1"), Additive(var=.2, name="A2"), Interaction(a="y.A1", b="y.A2", coef=.3), Noise(var=.5)]), "components[2]"),
    ("Effects-env-constant", "gxe", lambda: study([Additive(var=.4), Noise(var=.5), Interaction(a="y.additive", b="y.noise", coef=.3)]), "components[2]"),
    ("Effects-first-moment-zero", "equal effects", lambda: study([Additive(var=.5, dist="equal"), Noise(var=.5)]), "components[0].dist"),
    ("Effects-first-moment-zero", "explicit effects", lambda: study([Additive(var=.5, effects=[0.1, -0.1, 0.2]), Noise(var=.5)]), "components[0].effects"),
    ("No-mating-loops", "cycles and several mates", lambda: study(mating={"assortment": None, "forbid_cycles": False, "partners": {"q": [1.0, 0.5]}}), "mating.forbid_cycles"),
    ("Constant-freq", "fertility", lambda: study(mating={"offspring": {"kind": "equal", "fertility": ["y", 0.5]}}), "mating.offspring.fertility"),
    ("Constant-freq", "migration between differing demes", lambda: study(structure=islands(2, 0.05), founders=STRUCTURED), "structure.migration"),
    ("Independent-assortment", "linked map", lambda: study(genome={"kind": "uniform", "n_sites": 200, "n_chrom": 10, "morgans": 10.0}), "genome.kind"),
    ("Constant-fitness", "fertility", lambda: study(mating={"offspring": {"kind": "poisson", "fertility": ["y", 0.5]}}), "fertility"),
    ("Random-mating", "assortment", am_study, "mating.assortment"),
    ("Random-mating", "isolated demes", lambda: study(structure=islands(2, 0.0), founders=STRUCTURED), "structure"),
    ("Random-mating", "avoid relatives", lambda: study(mating={"avoid_relatives": 2}), "avoid_relatives"),
    ("GE-joint-indep-within", "group loaded on genetics", lambda: study([Additive(var=.4), Group(by="sibship", var=.1, corr_with="y.additive", r=.5), Noise(var=.4)]), "components[1]"),
    ("GE-joint-indep-across", "assortment", am_study, "mating.assortment"),
    ("Effects-second-moment-var-constant", "maf_min", lambda: study([Additive(var=.5, maf_min=0.05), Noise(var=.5)]), "components[0].maf_min"),
    ("Effects-second-moment-var-constant", "annotation", lambda: study([Additive(var=.5, sites=[1, 5, 9]), Noise(var=.5)]), "components[0].sites"),
    ("Effects-second-moment-var-constant", "explicit effects", lambda: study([Additive(var=.5, effects=[0.1, -0.1, 0.2]), Noise(var=.5)]), "components[0].effects"),
    ("Effects-second-moment-covar", "fixed sign count", lambda: study([Additive(var=.5, dist="equal_symmetric"), Noise(var=.5)]), "components[0].dist"),
    ("Effects-genotype-independence", "assortment", am_study, "mating.assortment"),
    ("Effects-genotype-independence", "fertility", lambda: study(mating={"offspring": {"kind": "equal", "fertility": ["y", 0.5]}}), "fertility"),
    ("Effects-alpha-minus-one", "alpha", lambda: study([Additive(var=.5, alpha=-0.5), Noise(var=.5)]), "components[0].alpha"),
    ("Effects-alpha-minus-one", "maf_min", lambda: study([Additive(var=.5, maf_min=0.1), Noise(var=.5)]), "components[0].maf_min"),
    ("Primary-AM", "random mating", lambda: study(), "mating.assortment"),
    ("Primary-AM", "component assortment", lambda: study(mating={"assortment": {"on": "y.additive", "r": 0.4}}), "assortment.on"),
    ("Primary-AM", "sex-specific", lambda: study(mating={"assortment": {"on": "y", "r": 0.4, "male_on": "y"}}), "male_on"),
    ("Primary-AM", "weighted index", lambda: study(mating={"assortment": {"on": {"y": 1.0}, "r": 0.4}}), "assortment.on"),
    ("Primary-AM", "r changes", lambda: study(schedule=[{"generations": 2, "mating": {"assortment": {"on": "y", "r": 0.4}}}, {"generations": 2, "mating": {"assortment": {"on": "y", "r": 0.2}}}]), "phase[1].mating.assortment"),
]

# boxes whose satisfying fixture is not the default (random mating) spec
SATISFYING = {"Primary-AM": am_study}


def test_the_table_covers_the_27_structural_boxes():
    assert len(BOXES) == 27
    by_box = {b for b, *_ in VIOLATIONS}
    assert by_box | CAPABILITY_BOXES == set(BOXES)
    assert not by_box & CAPABILITY_BOXES


@pytest.mark.parametrize("box", sorted(set(BOXES) - CAPABILITY_BOXES))
def test_a_satisfying_spec_holds(box):
    out = evaluate(BOXES[box], SATISFYING.get(box, study)())
    assert out.verdict is Verdict.HOLDS and out.because == [], (box, out)


@pytest.mark.parametrize("box,label,build,fragment", VIOLATIONS,
                         ids=[f"{b}-{label}" for b, label, _, _ in VIOLATIONS])
def test_a_violating_spec_is_violated_with_the_right_because(box, label, build, fragment):
    out = evaluate(BOXES[box], build())
    assert out.verdict is Verdict.VIOLATED, (box, label, out)
    assert any(fragment in b["path"] for b in out.because), (box, label, out.because)
    for b in out.because:
        assert set(b) >= {"path", "value", "reason"}
        json.dumps(b)


# --- capability boxes -------------------------------------------------------------------------

FLIP = {  # box -> (capability that flips, value, spec edit that then breaks it)
    "Biallelic": ("multiallelic", True, "population.genome.multiallelic"),
    "Discrete-generations": ("overlapping_generations", True, "population.overlapping_generations"),
    "No-mutation": ("mutation", True, "population.mutation_rate"),
    "No-recent-mutation": ("mutation", True, "population.mutation_rate"),
    "Segregation": ("meiotic_drive", True, "population.meiotic_drive"),
    "Outbred-founders": ("founder_alleles_identical_by_descent", True,
                         "population.founders.alleles_identical_by_descent"),
    "No-convergence": ("values_change_after_birth", True, "population.values_change_after_birth"),
}


def _set(spec, dotted, value):
    keys = dotted.split(".")
    cur = spec
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value
    return spec


@pytest.mark.parametrize("box", sorted(CAPABILITY_BOXES))
def test_capability_boxes_hold_by_construction(box):
    out = evaluate(BOXES[box], study())
    assert out.verdict is Verdict.BY_CONSTRUCTION and out.because == []


@pytest.mark.parametrize("box", sorted(CAPABILITY_BOXES))
def test_when_a_capability_flips_the_predicate_reads_the_spec(box, monkeypatch):
    cap, value, path = FLIP[box]
    monkeypatch.setitem(capmod._CAPABILITIES, cap, value)
    assert psg.capabilities()[cap] == value
    # the feature exists and the spec leaves it off: holds, no longer by construction
    assert evaluate(BOXES[box], study()).verdict is Verdict.HOLDS
    # the spec switches it on: violated, naming the spec path
    out = evaluate(BOXES[box], _set(study(), path, 1e-8 if cap == "mutation" else True))
    assert out.verdict is Verdict.VIOLATED
    assert any(b["path"] == path for b in out.because), out.because
    assert cap in out.because[0]["reason"]


@pytest.mark.parametrize("box", ["No-mutation", "No-recent-mutation"])
def test_mutation_capability_is_derived_from_the_spec_rate(box):
    """The simulator has de novo mutation: the capability follows population.mutation_rate."""
    zero = _set(study(), "population.mutation_rate", 0.0)
    assert psg.capabilities(zero)["mutation"] is False
    assert evaluate(BOXES[box], study()).verdict is Verdict.BY_CONSTRUCTION
    assert evaluate(BOXES[box], zero).verdict is Verdict.BY_CONSTRUCTION
    assert evaluate(BOXES[box], _set(study(), "population.mutation_rate", [0.0, 0.0])
                    ).verdict is Verdict.BY_CONSTRUCTION
    for rate in (1e-3, [0.0, 1e-3]):
        spec = _set(study(), "population.mutation_rate", rate)
        assert psg.capabilities(spec)["mutation"] is True
        assert psg.capabilities(spec["population"])["mutation"] is True   # a bare population
        out = evaluate(BOXES[box], spec)
        assert out.verdict is Verdict.VIOLATED
        assert out.because[0]["path"] == "population.mutation_rate"
        assert "mutation" in out.because[0]["reason"]


def test_population_spec_feeds_the_no_mutation_predicate():
    """A real population's spec: rate 0 holds by construction, rate > 0 violates No-mutation."""
    from popstatgensim.checks.predicates import study_view

    def spec(rate):
        pop = psg.Population(genome=psg.GenomeMap.uniform(50, n_chrom=1, morgans=1.0),
                             founders=psg.founders.Independent(n=20), seed=1, mutation_rate=rate)
        pop.run(1)
        return study_view(pop.spec())

    assert evaluate(BOXES["No-mutation"], spec(0.0)).verdict is Verdict.BY_CONSTRUCTION
    assert evaluate(BOXES["No-mutation"], spec(0.01)).verdict is Verdict.VIOLATED


def test_capabilities_returns_a_fresh_dict_with_the_documented_keys():
    caps = psg.capabilities()
    assert caps["ploidy"] == 2 and caps["mutation"] is False
    assert set(caps) == set(CAPABILITY_RULES)
    caps["mutation"] = True
    assert psg.capabilities()["mutation"] is False


def test_outbred_founders_after_the_founders_is_not_a_spec_property():
    out = evaluate({"named": "founders.alleles_not_ibd", "args": {"t_F": 3}}, study())
    assert out.verdict is Verdict.NOT_APPLICABLE and "pedigree" in out.because[0]["reason"]


# --- component tags ---------------------------------------------------------------------------

def test_component_tags():
    assert Additive(var=.1).tags() == Tags("genetic", frozenset({"own_genotype"}), True, False, True)
    d = Dominance(var=.1).tags()
    assert d.role == "genetic" and not d.linear_in_genotype and d.in_g      # D-0038: part of g
    assert not ParentalGenetic(var=.1).tags().in_g
    assert ParentalGenetic(var=.1).tags().reads == {"parental_genotype"}
    assert Noise(var=.1).tags().reads == {"noise"} and Noise(var=.1).tags().role == "environmental"
    g = Group(by="deme", var=.1, corr_with="y.additive", r=.2).tags()
    assert g.reads == {"group", "deme", "own_value"}
    assert Group(by="sibship", var=.1).tags().reads == {"group"}
    assert Group(by="site_type", var=.1).tags().attributes == ("site_type",)
    assert Field(var=.1, scale=1.0).tags().reads == {"deme"}
    assert Field(var=.1, scale=1.0, on=("x", "y")).tags().attributes == ("x", "y")
    assert Covariate(attr="sex", coef=1).tags().attributes == ("sex",)
    assert Covariate(attr="deme", coef=1).tags().reads == {"deme"}
    t = Transmission(source="y", coef=.1).tags()
    assert t.role == "relational" and t.reads == {"parental_value"}
    assert Causal(source="y.additive", coef=1).tags().reads == {"own_value"}
    i = Interaction(a="y.additive", b="y.noise", coef=1).tags()
    assert i.is_interaction and not i.linear_in_genotype


def test_effect_distributions_declare_their_properties():
    assert Additive(var=1, dist="normal").effect_tags() == {
        "symmetric": True, "independent_sites": True, "deterministic_magnitude": False,
        "drawn": True}
    assert Additive(var=1, dist="rademacher").effect_tags()["deterministic_magnitude"] is True
    assert Additive(var=1, dist="equal").effect_tags()["symmetric"] is False
    assert Additive(var=1, dist="equal_symmetric").effect_tags()["independent_sites"] is False
    assert Additive(var=1, dist=("mixture", [0.5, 0.5], [1.0, 2.0])).effect_tags()["symmetric"]
    assert Additive(effects=[1.0, 2.0]).effect_tags()["drawn"] is False


# --- information flow through references ------------------------------------------------------

def test_genetic_information_flows_through_references():
    sp = study([Additive(var=.4), Noise(var=.5), Causal(source="y.noise", coef=.5)])
    assert holds({"named": "trait.is_additive_phenotype"}, sp)           # environmental source
    sp = study([Additive(var=.4), Noise(var=.5), Causal(source="y.additive", coef=.5)])
    assert holds({"named": "trait.is_additive_phenotype"}, sp)           # genetic source: in g (D-0038)
    assert holds({"named": "trait.e_is_environmental"}, sp)
    two = {"a": {"components": comps(Additive(var=.4), Noise(var=.5))},
           "b": {"components": comps(Causal(source="a", coef=.5), Noise(var=.5))}}
    out = evaluate({"named": "trait.e_is_environmental"}, study(traits=two))
    assert [b["path"] for b in out.because] == ["population.traits.b.components[0]"]
    # the same trait asked for alone
    assert holds({"named": "trait.e_is_environmental", "args": {"trait": "a"}}, study(traits=two))
    # a transmission whose source has no genetic part is environmental
    sp = study([Noise(var=1.0, name="E1"), Transmission(source="y.E1", coef=.3)])
    assert holds({"named": "trait.e_is_environmental"}, sp)


def test_a_self_referencing_transmission_picks_up_genetics_from_the_fixed_point():
    sp = study([Transmission(source="y", coef=.3), Additive(var=.4), Noise(var=.5)])
    assert not holds({"named": "trait.e_is_environmental"}, sp)


def test_epistasis_and_gxe_are_told_apart():
    gxg = study([Additive(var=.2, name="A1"), Additive(var=.2, name="A2"),
                 Interaction(a="y.A1", b="y.A2", coef=.3), Noise(var=.5)])
    assert not holds({"named": "trait.genetic_value_additive"}, gxg)
    assert holds({"named": "trait.no_gxe"}, gxg)
    gxe = study([Additive(var=.4), Noise(var=.5), Interaction(a="y.additive", b="y.noise", coef=.3)])
    assert holds({"named": "trait.genetic_value_additive"}, gxe)
    assert not holds({"named": "trait.no_gxe"}, gxe)
    exe = study([Noise(var=.3, name="E1"), Noise(var=.3, name="E2"),
                 Interaction(a="y.E1", b="y.E2", coef=.3), Additive(var=.4)])
    assert holds({"named": "trait.no_gxe"}, exe) and holds({"named": "trait.genetic_value_additive"}, exe)


def test_g_is_the_genetic_value_of_the_own_genotype_d0038():
    """Which boxes each kind of component bears on (D-0038)."""
    A1, A2, A6, A7 = (BOXES[b] for b in ("Additive-phenotype", "GE-indep-within", "Additivity", "Linearity"))
    dom = study([Additive(var=.4), Dominance(var=.1), Noise(var=.5)])
    gxg = study([Additive(var=.2, name="A1"), Additive(var=.2, name="A2"),
                 Interaction(a="y.A1", b="y.A2", coef=.3), Noise(var=.5)])
    par = study([Additive(var=.4), ParentalGenetic(var=.1), Noise(var=.5)])
    gxe = study([Additive(var=.4), Noise(var=.5), Interaction(a="y.additive", b="y.noise", coef=.3)])
    # dominance: in g, so only Linearity breaks
    assert holds(A1, dom) and holds(A2, dom) and holds(A6, dom) and not holds(A7, dom)
    # gene-by-gene interaction: in g, so Additivity (and Linearity) break, not Additive-phenotype
    assert holds(A1, gxg) and holds(A2, gxg) and not holds(A6, gxg) and not holds(A7, gxg)
    # indirect genetic effect: in e, so the GE-independence box breaks, not Additive-phenotype
    assert holds(A1, par) and not holds(A2, par) and holds(A6, par) and holds(A7, par)
    # gene-by-environment interaction breaks Additive-phenotype (and GE-independence of e)
    assert not holds(A1, gxe) and not holds(A2, gxe) and holds(A6, gxe)
    # a link breaks Additive-phenotype only
    lnk = study(link={"kind": "threshold", "prevalence": .1})
    assert not holds(A1, lnk) and holds(A2, lnk)


def test_in_g_is_resolved_through_references():
    from popstatgensim.traits.components.base import g_components

    by = {"y": [Additive(var=.2, name="A1"), Dominance(var=.1), Noise(var=.3),
                ParentalGenetic(var=.1), Interaction(a="y.A1", b="y.dominance", coef=.2, name="GG"),
                Interaction(a="y.A1", b="y.noise", coef=.2, name="GE"),
                Causal(source="y.A1", coef=.5, name="CA"), Causal(source="y.noise", coef=.5, name="CE"),
                Transmission(source="y.A1", coef=.2, name="T")]}
    assert {c for _, c in g_components(by)} == {"A1", "dominance", "GG", "CA"}


def test_unknown_references_and_traits_are_errors_not_verdicts():
    with pytest.raises(PredicateError, match="no such component"):
        evaluate({"named": "trait.no_gxe"}, study([Additive(var=.4), Causal(source="y.Q", coef=1)]))
    with pytest.raises(PredicateError, match="no trait 'z'"):
        evaluate({"named": "trait.no_gxe", "args": {"trait": "z"}}, study())


# --- path predicates and combinators ----------------------------------------------------------

def test_path_operators():
    sp = study()
    ok = [{"path": "population.genome.kind", "equals": "unlinked"},
          {"path": "population.genome.kind", "in": ["unlinked", "uniform"]},
          {"path": "population.structure", "is_null": True},
          {"path": "population.genome.n_sites", "not_null": True},
          {"path": "population.genome.n_sites", "lt": 201, "ge": 200},
          {"path": "population.genome.n_sites", "le": 200, "gt": 199}]
    assert all(holds(p, sp) for p in ok)
    out = evaluate({"path": "population.genome.n_sites", "lt": 100}, sp)
    assert out.verdict is Verdict.VIOLATED and out.because[0]["value"] == 200
    assert not holds({"path": "population.genome.kind", "in": ["uniform"]}, sp)
    assert not holds({"path": "population.structure", "not_null": True}, sp)
    assert not holds({"path": "population.genome.n_sites", "equals": True}, sp)    # bool is not 1
    assert holds({"path": "population.nonexistent", "default": None, "is_null": True}, sp)
    with pytest.raises(PredicateError, match="not in the spec"):
        evaluate({"path": "population.nonexistent", "is_null": True}, sp)
    with pytest.raises(PredicateError, match="no operator"):
        evaluate({"path": "population.genome.kind"}, sp)


def test_every_and_some_over_components():
    sp = study([Additive(var=.4), Noise(var=.5), Group(by="sibship", var=.1)])
    comps_path = "population.traits.y.components"
    allowed = {"every": comps_path, "satisfies": {"path": "kind", "in": ["additive", "noise"]}}
    out = evaluate(allowed, sp)
    assert out.verdict is Verdict.VIOLATED
    assert out.because[0]["path"] == "population.traits.y.components[2].kind"
    assert out.because[0]["value"] == "group"
    assert holds({"some": comps_path, "satisfies": {"path": "kind", "equals": "noise"}}, sp)
    assert not holds({"some": comps_path, "satisfies": {"path": "kind", "equals": "field"}}, sp)
    assert holds({"every": comps_path, "satisfies": {"path": "kind", "in": ["additive", "noise", "group"]}}, sp)
    assert holds({"every": "population.traits",
                  "satisfies": {"path": "link", "is_null": True}}, sp)


def test_combinators_and_by_construction():
    sp = study()
    yes, no = {"path": "population.structure", "is_null": True}, {"path": "population.structure", "not_null": True}
    cap = {"capability": "mutation"}
    assert evaluate({"all": [yes, yes]}, sp).verdict is Verdict.HOLDS
    assert evaluate({"all": [cap, cap]}, sp).verdict is Verdict.BY_CONSTRUCTION
    assert evaluate({"all": [cap, yes]}, sp).verdict is Verdict.HOLDS
    assert evaluate({"all": [yes, no]}, sp).verdict is Verdict.VIOLATED
    assert evaluate({"any": [no, yes]}, sp).verdict is Verdict.HOLDS
    assert evaluate({"any": [no, cap]}, sp).verdict is Verdict.BY_CONSTRUCTION
    out = evaluate({"any": [no, no]}, sp)
    assert out.verdict is Verdict.VIOLATED and len(out.because) == 2
    assert evaluate({"not": no}, sp).verdict is Verdict.HOLDS
    assert evaluate({"not": yes}, sp).verdict is Verdict.VIOLATED
    assert evaluate({"not": cap}, sp).verdict is Verdict.VIOLATED       # by construction is not "not"


def test_malformed_predicates_raise():
    for bad in ({"hello": 1}, {"named": "no.such"}, {"capability": "telepathy"},
                {"every": "population.traits"}, {"phase": 7, "path": "mating.assortment", "is_null": True}):
        with pytest.raises(PredicateError):
            evaluate(bad, study())
    with pytest.raises(PredicateError):
        evaluate({"all": [{"phase": "all", "named": "mating.is_random"}]}, study())


# --- phases -----------------------------------------------------------------------------------

def test_phase_selector_and_overrides_that_stay_in_force():
    sp = am_study()
    p = {"path": "mating.assortment", "is_null": True}
    assert holds({"phase": "first", **p}, sp)
    out = evaluate({"phase": "all", **p}, sp)
    assert out.verdict is Verdict.VIOLATED and out.because[0]["phase"] == 1
    assert out.because[0]["path"] == "phase[1].mating.assortment"
    assert not holds({"phase": "last", **p}, sp)
    assert not holds({"phase": 1, **p}, sp) and holds({"phase": 0, **p}, sp)
    assert holds({"phase": "any", **p}, sp)
    # an override persists into later phases that do not restate it
    sp = study(schedule=[{"generations": 1, "mating": {"assortment": {"on": "y", "r": .3}}},
                         {"generations": 1}])
    assert not holds({"phase": "last", **p}, sp)
    assert [v["phase"] for v in phase_views(study_view(sp))] == [0, 1]
    # a combinator inside a phase selector
    q = {"phase": "all", "any": [{"path": "mating.forbid_cycles", "equals": True},
                                 {"path": "mating.partners.q", "equals": [1.0]}]}
    assert holds(q, study())


def test_zero_generation_phases_set_mating_without_being_a_phase():
    sp = study(schedule=[{"generations": 0, "mating": {"assortment": {"on": "y", "r": .3}}},
                         {"generations": 2}])
    views = phase_views(study_view(sp))
    assert [v["phase"] for v in views] == [1] and views[0]["mating"]["assortment"]["r"] == .3


def test_spec_without_a_schedule_is_read_through_its_base_mating():
    sp = study(schedule=[], mating={"assortment": {"on": "y", "r": .5}})
    assert not holds({"named": "mating.is_random"}, sp)
    assert holds({"named": "mating.is_primary_am", "args": {"phase": "last"}}, sp)


def test_panmictic_structure_counts_as_one_deme():
    mix = {"sizes": [100, 100], "migration": [[.5, .5], [.5, .5]]}
    assert holds({"named": "mating.is_random"}, study(structure=mix))
    assert holds({"named": "mating.is_random"}, study(structure={"sizes": [100]}))
    assert not holds({"named": "mating.is_random"}, study(structure={"sizes": [100, 100]}))


def test_zero_r_assortment_is_random_mating():
    sp = study(mating={"assortment": {"on": "y", "r": 0.0}})
    assert holds({"named": "mating.is_random"}, sp)


def test_primary_am_names_the_trait():
    assert holds({"named": "mating.is_primary_am", "args": {"on": "y"}}, am_study())
    out = evaluate({"named": "mating.is_primary_am", "args": {"on": "z"}}, am_study())
    assert out.verdict is Verdict.VIOLATED and "expected assortment on 'z'" in out.because[0]["reason"]


def test_deme_environment_is_fine_without_demes():
    sp = study([Additive(var=.4), Group(by="deme", var=.1), Noise(var=.5)])
    assert holds({"named": "trait.env_independent_of_genetics"}, sp)
    sp = study([Additive(var=.4), Covariate(attr="sex", coef=1.0), Noise(var=.5)])
    assert holds({"named": "trait.env_independent_of_genetics"}, sp)


def test_migration_between_identical_demes_leaves_frequencies_alone():
    sp = study(structure=islands(2, 0.05))            # independent founders: one frequency pool
    assert holds(BOXES["Constant-freq"], sp)


def test_genome_kinds():
    ok = [{"kind": "unlinked_sites", "n_sites": 10}, {"kind": "unlinked", "n_sites": 10},
          {"kind": "arrays", "unlinked": True}, {"kind": "uniform", "n_sites": 10, "n_chrom": 10, "morgans": 1.0}]
    bad = [{"kind": "human_like", "n_sites": 10, "n_chrom": 22}, {"kind": "arrays", "unlinked": False},
           {"kind": "uniform", "n_sites": 10, "n_chrom": 2, "morgans": 1.0}]
    assert all(holds({"named": "genome.is_unlinked"}, study(genome=g)) for g in ok)
    assert not any(holds({"named": "genome.is_unlinked"}, study(genome=g)) for g in bad)


def test_genome_no_interference():
    assert holds({"named": "genome.no_interference"},
                 study(genome={"kind": "human_like", "n_sites": 10}))
    assert not holds({"named": "genome.no_interference"},
                     study(genome={"kind": "human_like", "n_sites": 10, "interference_nu": 4.0}))


def test_founders_in_equilibrium():
    assert holds({"named": "founders.in_equilibrium"}, study())
    assert not holds({"named": "founders.in_equilibrium"}, study(founders=STRUCTURED))


def test_every_registered_name_is_documented():
    names = named_predicates()
    assert len(names) >= 20
    for n in names:
        from popstatgensim.checks import predicates
        assert predicates._NAMED[n].__doc__, n


# --- on the spec that Population.spec() writes today ------------------------------------------

def real_spec(assort=None, link=None, extra=()):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, n_causal=50), *extra, psg.Noise(var=0.5), link=link)
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(100),
                         founders=psg.founders.Independent(n=60), traits=arch,
                         mating=psg.Mating(assortment=assort),
                         structure=psg.Structure.panmictic(60), seed=1)
    pop.run(2)
    pop.run(1, mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)))
    return pop.spec()


def test_predicates_read_the_spec_population_writes_today():
    spec = real_spec()
    assert isinstance(spec["traits"], dict) and len(spec["schedule"]) == 2
    assert holds(BOXES["Additive-phenotype"], spec)
    assert holds(BOXES["GE-indep-within"], spec)
    assert holds(BOXES["Independent-assortment"], spec)
    assert evaluate(BOXES["No-mutation"], spec).verdict is Verdict.BY_CONSTRUCTION
    out = evaluate(BOXES["Random-mating"], spec)
    assert out.verdict is Verdict.VIOLATED and out.because[0]["path"] == "phase[1].mating.assortment"
    assert holds(BOXES["Primary-AM"], spec)
    assert not holds(BOXES["Env-indep"], spec)                    # assortment in phase 1
    spec2 = real_spec(extra=(psg.Dominance(var=0.1),))
    assert holds(BOXES["Additive-phenotype"], spec2) and not holds(BOXES["Linearity"], spec2)   # D-0038
    assert not holds(BOXES["Additive-phenotype"], real_spec(link=psg.Threshold(prevalence=0.2)))


def test_added_traits_are_part_of_the_view():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, n_causal=50), psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(100),
                         founders=psg.founders.Independent(n=60), traits=arch,
                         structure=psg.Structure.panmictic(60), seed=1)
    pop.run(2)
    assert holds(BOXES["Additive-phenotype"], pop.spec())
    pop.add_trait("z", psg.Additive(var=0.3, n_causal=50), psg.Noise(var=0.5),
                  psg.Interaction(a="z.additive", b="z.noise", coef=0.2))
    out = evaluate(BOXES["Additive-phenotype"], pop.spec())
    assert out.verdict is Verdict.VIOLATED and ".z." in out.because[0]["path"]
    assert holds({"named": "trait.is_additive_phenotype", "args": {"trait": "y"}}, pop.spec())


def test_evaluate_does_not_modify_the_spec():
    sp = am_study()
    before = copy.deepcopy(sp)
    for box in BOXES.values():
        evaluate(box, sp)
    assert sp == before


def test_the_study_spec_form_of_the_study_package():
    """Traits as ``{traits: [...], correlations}``, ``added_traits`` and a replace-semantics schedule."""
    sp = am_study()
    pop = sp["population"]
    pop["traits"] = {"traits": [{"name": "y", **pop["traits"]["y"]}], "correlations": []}
    pop["added_traits"] = []
    assert holds(BOXES["Additive-phenotype"], sp)
    pop["added_traits"] = [{"trait": {"name": "z", "link": None,
                                      "components": comps(Additive(var=.3), Noise(var=.5),
                                                          Interaction(a="z.additive", b="z.noise", coef=.2))},
                            "correlations": [], "after": 2}]
    out = evaluate(BOXES["Additive-phenotype"], sp)
    assert out.verdict is Verdict.VIOLATED and ".z." in out.because[0]["path"]
    assert holds(BOXES["Primary-AM"], sp)


# --- effects drawn without rescaling (toy-run triage, item 11) -----------------------------------

def test_effects_rescaled_by_their_draw_violate_the_no_rescaling_clause():
    """Many-variants and Effects-second-moment-var-constant speak of the spread of effect draws:
    `calibrate: genic` rescales every draw to the target variance, so they cannot hold there."""
    pred = {"named": "effects.not_rescaled"}
    for cal in ("genic", "realized"):
        out = evaluate(pred, study([Additive(var=.5, calibrate=cal), Noise(var=.5)]))
        assert out.verdict is Verdict.VIOLATED
        assert out.because[0]["path"].endswith("components[0].calibrate")
        assert f"calibrate: {cal}" in out.because[0]["reason"]
    assert evaluate(pred, study([Additive(var=.5, calibrate="none"), Noise(var=.5)])).verdict is Verdict.HOLDS
    # as the box's second clause beside the frequency form
    box = {"all": [{"named": "effects.frequency_form"}, pred]}
    assert evaluate(box, study([Additive(var=.5, calibrate="genic"), Noise(var=.5)])).verdict is Verdict.VIOLATED
    assert evaluate(box, study([Additive(var=.5, calibrate="none"), Noise(var=.5)])).verdict is Verdict.HOLDS


# --- Founder-alleles (S-law) and founder-alleles-not-ibd, current psgw relative_covariance -----

def _founders_study(gen):
    """A study whose founders are the spec of a real generator, through Population.spec()."""
    pop = psg.Population(genome=psg.GenomeMap.uniform(20, n_chrom=1, morgans=1.0), founders=gen,
                         seed=1)
    pop.run(1)
    return study_view(pop.spec())


def _leaf(name, n=10, fst=0.0):
    return psg.founders.Node(name=name, n=n, fst=fst)


INDEP = {"named": "founders.independent_alleles"}


def test_founder_alleles_holds_for_independent_founders():
    assert evaluate(INDEP, study()).verdict is Verdict.HOLDS
    assert evaluate(INDEP, _founders_study(psg.founders.Independent(n=20))).verdict is Verdict.HOLDS


def test_founder_alleles_holds_for_one_undrifted_deme_only():
    one = psg.founders.Structured(tree=_leaf("d"))
    assert evaluate(INDEP, _founders_study(one)).verdict is Verdict.HOLDS
    drift = psg.founders.Structured(tree=_leaf("d", fst=0.05))
    out = evaluate(INDEP, _founders_study(drift))
    assert out.verdict is Verdict.VIOLATED and "drift" in out.because[0]["reason"]
    two = psg.founders.Structured(tree=psg.founders.Node(children=(_leaf("a"), _leaf("b"))))
    out = evaluate(INDEP, _founders_study(two))
    assert out.verdict is Verdict.VIOLATED and out.because[0]["path"] == "population.founders.tree"
    out = evaluate(INDEP, study(founders=STRUCTURED))
    assert out.verdict is Verdict.VIOLATED
    adm = psg.founders.Structured(tree=psg.founders.Node(children=(_leaf("a"), _leaf("b"))),
                                  admixture=("dirichlet", 1.0), n_admixed=5)
    out = evaluate(INDEP, _founders_study(adm))
    assert any(b["path"] == "population.founders.admixture" for b in out.because)


def test_founder_alleles_violated_by_copying_and_coalescent():
    cop = psg.founders.Copying(base=psg.founders.Independent(n=20), panel_size=5,
                               switches_per_morgan=2.0)
    out = evaluate(INDEP, _founders_study(cop))
    assert out.verdict is Verdict.VIOLATED and out.because[0]["path"] == "population.founders.kind"
    assert "correlated" in out.because[0]["reason"]
    out = evaluate(INDEP, study(founders={"kind": "coalescent", "samples": {"pop": 10}}))
    assert out.verdict is Verdict.VIOLATED
    out = evaluate(INDEP, study(founders={"kind": "tree_sequence", "paths": ["a.trees"],
                                          "recombination_rate": 1e-8}))
    assert out.verdict is Verdict.VIOLATED


def test_founder_alleles_of_given_haplotypes_is_a_property_of_the_data():
    out = evaluate(INDEP, study(founders={"kind": "from_arrays"}))
    assert out.verdict is Verdict.NOT_APPLICABLE


def test_founder_alleles_not_ibd_is_a_claim_kept_apart_from_the_law():
    """The claim holds for every founder model psgs has (no shared origin at t_F = 0), also
    for those that break Founder-alleles."""
    claim = {"named": "founders.alleles_not_ibd", "args": {"t_F": 0}}
    for founders in (None, STRUCTURED):
        spec = study() if founders is None else study(founders=founders)
        assert evaluate(claim, spec).verdict is Verdict.BY_CONSTRUCTION
        assert evaluate(INDEP, spec).verdict is (Verdict.HOLDS if founders is None
                                                 else Verdict.VIOLATED)
