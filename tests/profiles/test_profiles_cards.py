"""Sampling statements (P6): the read-off and joint predicates of `checks.sampling`, and the
profile cards (`profiles.card`, `profiles.statements`), including that every registered profile's
card lists exactly the verdicts the predicates compute."""

from __future__ import annotations

import copy
import re

import pytest

from popstatgensim import profiles
from popstatgensim.checks import predicates as pr
from popstatgensim.checks.sampling import ASCERTAINMENT_STATEMENTS, JOINT_STATEMENTS
from popstatgensim.profiles.cards import POPULATION_STATEMENTS

pytestmark = pytest.mark.filterwarnings("ignore")


def _refs(kinds=("population", "ascertainment", "simulation")):
    out = []
    for row in profiles.list():
        if row["kind"] in kinds:
            out += [f"{row['kind']}:{row['name']}@{v}" for v in row["versions"]]
    return out


def _v(name, study, **args):
    """The verdict, or the value of a value outcome (``ascertainment.relatedness``)."""
    o = pr.evaluate({"named": name, **({"args": args} if args else {})}, study)
    return o.value or o.verdict.value


def _alone(design: dict) -> dict:
    return {"population": {}, "cohorts": {"c": {"ascertain": design}}}


def _design(*stages, sample=None, places=None) -> dict:
    from popstatgensim.cohort.ascertainment import Ascertainment

    d = {"name": "t", "stages": list(stages)}
    if sample:
        d["sample"] = sample
    if places:
        d["places"] = places
    return Ascertainment.from_dict(d).to_dict()


ELIGIBLE = {"name": "eligible", "at_risk": {"birth_year": [1940, 1970]}}


def _drawn(**kw):
    st = {"name": "drawn", "at_risk": {"stage": "eligible"}, "link": "logit",
          "base": {"rate": 0.1}}
    st.update(kw)
    return st


def _verdicts(design, names=ASCERTAINMENT_STATEMENTS, study=None, **args):
    s = study or _alone(design)
    return {n.split(".", 1)[1]: _v(n, s, **args) for n in names}


# -- the registered profiles ---------------------------------------------------------------------

H, V, NA = "holds", "violated", "not_applicable"
R, E, D = "at_random", "enriched", "depleted"
# uniform, relatedness, ignorable_genotype, no_selection_on_segregation, no_structure.broad,
# no_structure.fine
ALONE = {
    "ascertainment:uniform@1": (H, R, H, H, H, H),
    "ascertainment:window@1": (H, R, H, H, H, H),
    "ascertainment:dense@1": (H, R, H, H, H, H),
    "ascertainment:sparse_window@1": (H, R, H, H, H, H),
    "ascertainment:sparse_all_ages@1": (H, R, H, H, H, H),
    "ascertainment:generations@1": (V, R, H, H, H, H),
    "ascertainment:ukb_like@1": (V, E, H, H, H, V),
    "ascertainment:ukb_like@2": (V, E, H, H, H, V),
    "ascertainment:ukb_like@3": (V, E, V, H, V, V),
    "ascertainment:ukb_like@4": (V, E, V, H, V, V),
    "ascertainment:ukb_like@5": (V, E, V, H, V, V),
}
# ignorable_genotype, no_selection_on_segregation, no_structure.broad, no_structure.fine,
# ignorable_phenotype
JOINT = {
    "simulation:ukb_like@1": (H, H, H, V, NA),
    "simulation:ukb_like@2": (H, H, H, V, NA),
    "simulation:ukb_like@3": (V, H, V, V, NA),
    "simulation:ukb_like@4": (V, H, V, V, NA),
    "simulation:ukb_like@5": (V, H, V, V, NA),
    "simulation:ukb_like@6": (V, H, V, V, NA),
    "simulation:ukb_like@7": (V, H, V, V, NA),
}


def _vals(outcomes):
    return tuple(o.value or o.verdict.value for o in outcomes.values())


def test_every_registered_ascertainment_and_simulation_profile_has_expected_verdicts():
    assert set(ALONE) == set(_refs(("ascertainment",)))
    assert set(JOINT) == set(_refs(("simulation",)))
    for ref, want in ALONE.items():
        st = profiles.statements(ref)
        assert _vals(st["ascertainment"]) == want, ref
        assert st["joint"] == {} and st["population"] == {}
    for ref, want in JOINT.items():
        st = profiles.statements(ref)
        assert _vals(st["joint"]) == want, ref
        A = profiles.get(ref).ascertainment_profile
        assert st["ascertainment"].keys() == profiles.statements(A)["ascertainment"].keys()


def test_ukb_like_3_reads_places_and_relatives():
    st = profiles.statements("simulation:ukb_like@3")
    places = {"cohorts.cohort.ascertain.stages[1].at_risk.attribute.center_distance",
              "cohorts.cohort.ascertain.stages[2].terms[0]"}
    why = st["joint"]["joint.no_structure.broad"].because
    assert {b["path"] for b in why} == places
    assert all("structured" in b["reason"] for b in why)
    fine = st["joint"]["joint.no_structure.fine"].because
    assert places <= {b["path"] for b in fine}
    assert any("relatives close together" in b["reason"] for b in fine)
    assert any("stages[3]" in b["path"] for b in fine)       # family referral
    rel = st["ascertainment"]["ascertainment.relatedness"]
    assert rel.value == E and {b["direction"] for b in rel.because} == {E}
    pop = st["population"]
    assert pop["structure.panmictic"].verdict.value == V
    assert pop["mating.no_assortment"].verdict.value == V      # age matching


@pytest.mark.parametrize("ref", _refs())
def test_card_matches_the_predicates(ref):
    """Each card lists every statement once, with the verdict the predicates give on an
    independently built spec."""
    p = profiles.get(ref)
    text = profiles.card(ref)
    statements = text[text.index("## Statements"):]
    rows = dict(re.findall(r"^\| `([a-z_.]+)` \| ([^|]+?) \|", statements, flags=re.M))
    P = p.population_profile if p.kind == "simulation" else p if p.kind == "population" else None
    A = p.ascertainment_profile if p.kind == "simulation" else \
        p if p.kind == "ascertainment" else None
    want = {}
    pop = None
    if P is not None:
        n = P.size.fitted_at[0] if P.size.fitted_at else 1000
        pop = P.spec(int(n), seed=0).to_dict()
        want.update({k: pr.evaluate({"named": k}, pop).verdict.value
                     for k in POPULATION_STATEMENTS})
    if A is not None:
        a = A.modify(fraction=0.01) if A.family_name == "uniform" else A
        design = a.design(P.provides if P is not None else None).to_dict()
        want.update({k: _v(k, _alone(design)) for k in ASCERTAINMENT_STATEMENTS})
        if pop is not None:
            study = {"population": pop, "cohorts": {"x": {"ascertain": design}}}
            want.update({k: _v(k, study) for k in JOINT_STATEMENTS})
    mark = {"holds": "holds", "by_construction": "holds (by construction)",
            "violated": "violated", "not_applicable": "n/a", "at_random": "at random",
            "enriched": "enriched", "depleted": "depleted", "mixed": "mixed"}
    assert rows == {k: mark[v] for k, v in want.items()}
    assert text.startswith(f"# `{p.label}`")
    assert "## Statements" in text


def test_card_of_a_simulation_profile_has_parts_targets_and_fit():
    text = profiles.card("simulation:ukb_like@3")
    assert "population: `population:uk_1900_1970@3`" in text
    assert "`targets:ukb_family_counts@1`: 12 entries" in text
    assert "No fit record yet." not in text and "## Fit\n\nRecord " in text
    with pytest.raises(profiles.ProfileError, match="names no kind"):
        profiles.card("ukb_like@3")
    with pytest.raises(profiles.ProfileError, match="only population"):
        profiles.statements("targets:ukb_family_counts@1")
    t = profiles.card("targets:ukb_family_counts@1")
    assert t.startswith("# `targets:ukb_family_counts@1`") and t.count("\n| ") == 13


def test_card_of_a_modified_profile():
    P = profiles.population("uk_1900_1970@3").modify(mpf_scale=0.2)
    text = profiles.card(P)
    assert text.startswith("# `population:uk_1900_1970@3+mods`")
    assert "overrides: mpf_scale" in text


def test_null_card_names_the_use_parameters():
    text = profiles.card("ascertainment:uniform@1")
    assert "Read with `fraction=0.01`" in text
    st = profiles.statements(profiles.ascertainment("uniform", n=500))
    assert st["use"] == {}


# -- the design alone ------------------------------------------------------------------------------

def test_census_exact_n_and_bernoulli_are_uniform_and_at_random():
    census = _design(ELIGIBLE)
    exact = _design(ELIGIBLE, {"name": "drawn", "at_risk": {"stage": "eligible"},
                               "draw": {"n": 100}})
    rate = _design(ELIGIBLE, _drawn())
    for d in (census, exact, rate):
        assert set(_verdicts(d).values()) == {H, R}
    for asc in (0.3, None):
        study = {"population": {}, "cohorts": {"c": {"ascertain": asc}}}
        assert {_v(n, study) for n in ASCERTAINMENT_STATEMENTS} == {H, R}


def test_terms_shared_effects_quotas_and_units():
    by_year = _design(ELIGIBLE, _drawn(terms=[{"on": "birth_year", "slope": 0.1}]))
    assert _verdicts(by_year) == {"uniform": V, "relatedness": R, "ignorable_genotype": H,
                                  "no_selection_on_segregation": H, "no_structure.broad": H,
                                  "no_structure.fine": H}
    inert = _design(ELIGIBLE, _drawn(terms=[{"on": "birth_year", "slope": 0.0}],
                                     shared=[{"by": "sibship", "sd": 0.0}]))
    assert set(_verdicts(inert).values()) == {H, R}
    fam = _verdicts(_design(ELIGIBLE, _drawn(shared=[{"by": "nuclear_family", "sd": 0.5}])))
    assert fam["relatedness"] == E and fam["no_structure.fine"] == V
    assert fam["ignorable_genotype"] == H and fam["no_structure.broad"] == H
    kin = _design(ELIGIBLE, _drawn(shared=[{"by": "kinship", "variance": 0.1}]))
    assert _verdicts(kin) == {"uniform": V, "relatedness": E, "ignorable_genotype": V,
                              "no_selection_on_segregation": H, "no_structure.broad": H,
                              "no_structure.fine": V}
    quota = _design(ELIGIBLE, {"name": "drawn", "at_risk": {"stage": "eligible"},
                               "draw": {"by": "sex", "quota": {"female": 10, "male": 5}}})
    assert _verdicts(quota)["uniform"] == V and _verdicts(quota)["relatedness"] == R
    units = _design(ELIGIBLE, _drawn(base={"rate": 0.1}, draw={"units": "sibship"}))
    assert _verdicts(units)["relatedness"] == E and _verdicts(units)["no_structure.fine"] == V


def test_trait_deme_and_values_terms():
    trait = _design(ELIGIBLE, _drawn(terms=[{"on": "trait", "name": "y", "slope": 0.3}]))
    assert _verdicts(trait) == {"uniform": V, "relatedness": R, "ignorable_genotype": V,
                                "no_selection_on_segregation": V, "no_structure.broad": V,
                                "no_structure.fine": H}
    deme = _design(ELIGIBLE, _drawn(shared=[{"by": "community", "sd": 0.4}]))
    assert _verdicts(deme) == {"uniform": V, "relatedness": R, "ignorable_genotype": V,
                               "no_selection_on_segregation": H, "no_structure.broad": V,
                               "no_structure.fine": V}   # a deme read, as a place read (D-0131)
    vals = _design({"name": "v", "link": "identity", "terms": [{"values": [0.1, 0.2]}]})
    v = _verdicts(vals)
    assert v["relatedness"] == R and v["ignorable_genotype"] == V and v["uniform"] == V
    assert v["no_structure.broad"] == V and v["no_structure.fine"] == V


def test_relatedness_directions_and_pruning_is_not_sampling():
    """Family referral enriches; a negative relatives_in term or a stage that admits only
    unrelated people depletes (no registered design does that yet, D-0131); the cohort's own
    unrelated subset is an analysis step and is not read."""
    refer = _design(ELIGIBLE, {"name": "kin", "at_risk": {"relative_of": "eligible",
                                                           "relations": "full_siblings"},
                               "link": "noisy_or",
                               "terms": [{"on": "relatives_in", "relation": "full_siblings",
                                          "prob": 0.3}]})
    r = _verdicts(refer)
    assert r["relatedness"] == E and r["no_structure.fine"] == V
    assert r["no_structure.broad"] == H and r["ignorable_genotype"] == H
    avoid = _design(ELIGIBLE, {"name": "second", "at_risk": {"stage": "eligible"},
                               "base": {"rate": 0.1},
                               "terms": [{"on": "relatives_in", "relation": "full_siblings",
                                          "of": "second", "log_odds": -2.0}]})
    a = _verdicts(avoid)
    assert a["relatedness"] == D and a["no_structure.fine"] == H
    only_unrelated = _design({"name": "u", "at_risk": {"birth_year": [1940, 1970],
                                                       "unrelated": {"max_kinship": 0.05}}})
    u = _verdicts(only_unrelated)
    assert u["relatedness"] == D and u["no_structure.fine"] == H and u["uniform"] == V
    pruned = {"population": {}, "cohorts": {"c": {"ascertain": _design(ELIGIBLE),
                                                  "unrelated": {"max_kinship": 0.05},
                                                  "with_parents": True}}}
    assert {_v(n, pruned) for n in ASCERTAINMENT_STATEMENTS} == {H, R}
    uniform = {"population": {}, "cohorts": {"c": {"ascertain": 0.1, "with_parents": True}}}
    assert _v("ascertainment.uniform", uniform) == H


def test_place_counts_against_fine_only_when_relatives_stay_close():
    place = _design(ELIGIBLE, _drawn(terms=[{"on": "center", "levels": {"0": 0.5}}]),
                    places={"center": {"points": {"a": [0.0, 0.0], "b": [1.0, 1.0]}}})
    alone = _verdicts(place)
    assert alone["no_structure.broad"] == V and alone["no_structure.fine"] == V
    uk3 = profiles.population("uk_1900_1970@3")
    near = uk3.spec(int(uk3.size.fitted_at[0]), seed=0).to_dict()
    far = copy.deepcopy(near)
    far["structure"]["dispersal"] = {"stay": 0.0, "scale": 25.4, "long": 1.0, "balance": True}
    far["structure"]["family_moves"] = None
    for entry in far.get("schedule") or ():
        if isinstance(entry.get("structure"), dict):
            entry["structure"].update(dispersal=far["structure"]["dispersal"], family_moves=None)
    assert _v("joint.no_structure.fine", _with(near, place)) == V
    assert _v("joint.no_structure.fine", _with(far, place)) == H


def test_deme_counts_against_fine_only_when_demes_keep_lineages_together(demes, panmictic):
    deme = _design(ELIGIBLE, _drawn(terms=[{"on": "deme", "levels": {"0": 0.5}}]))
    alone = _verdicts(deme)
    assert alone["no_structure.broad"] == V and alone["no_structure.fine"] == V
    assert _v("joint.no_structure.fine", _with(demes, deme)) == V          # no migration
    assert _v("joint.no_structure.fine", _with(panmictic, deme)) == H
    mixing = copy.deepcopy(demes)
    mixing["structure"]["migration"] = [[0.5, 0.5], [0.5, 0.5]]            # demes mix at random
    assert _v("joint.no_structure.fine", _with(mixing, deme)) == H


def test_a_cohort_must_be_named_when_there_are_several():
    study = {"population": {}, "cohorts": {"a": {"ascertain": 0.1}, "b": {"ascertain": 0.2}}}
    with pytest.raises(pr.PredicateError, match="give cohort="):
        pr.evaluate({"named": "ascertainment.uniform"}, study)
    assert _v("ascertainment.uniform", study, cohort="a") == H


# -- the design with its population -----------------------------------------------------------------

@pytest.fixture(scope="module")
def assortative():
    return profiles.population("assortative").spec(1000, seed=0).to_dict()


@pytest.fixture(scope="module")
def demes():
    return profiles.population("demes").spec(1000, seed=0).to_dict()


@pytest.fixture(scope="module")
def panmictic():
    return profiles.population("random_mating").spec(1000, seed=0).to_dict()


def _with(pop, design, traits=None):
    pop = copy.deepcopy(pop)
    if traits is not None:
        pop["traits"] = {"traits": traits, "correlations": []}
    return {"population": pop, "cohorts": {"c": {"ascertain": design}}}


NOISE = {"kind": "noise", "name": "noise", "var": 1.0}
ADD = {"kind": "additive", "name": "additive", "var": 0.5, "n_causal": 10}


def test_joint_trait_terms_depend_on_the_trait(assortative):
    on_y = _design(ELIGIBLE, _drawn(terms=[{"on": "trait", "name": "y", "slope": 0.3}]))
    heritable = _with(assortative, on_y)
    assert _verdicts(on_y, JOINT_STATEMENTS, heritable) == dict(
        **{"ignorable_genotype": V, "no_selection_on_segregation": V, "no_structure.broad": H,
           "no_structure.fine": H, "ignorable_phenotype": V})
    noise_only = _with(assortative, on_y, [{"name": "y", "components": [NOISE]}])
    assert _verdicts(on_y, JOINT_STATEMENTS, noise_only) == dict(
        **{"ignorable_genotype": H, "no_selection_on_segregation": H, "no_structure.broad": H,
           "no_structure.fine": H, "ignorable_phenotype": V})
    two = _with(assortative, on_y, [{"name": "y", "components": [NOISE]},
                                    {"name": "z", "components": [ADD, NOISE]}])
    assert _v("joint.ignorable_phenotype", two, trait="z") == H
    assert _v("joint.ignorable_phenotype", two, trait="y") == V
    missing = _with(assortative, on_y, [{"name": "z", "components": [NOISE]}])
    assert _v("joint.ignorable_genotype", missing) == V
    assert _v("joint.ignorable_phenotype", missing, trait="w") == NA


def test_joint_geography_depends_on_structure(demes, panmictic):
    deme = _design(ELIGIBLE, _drawn(terms=[{"on": "deme", "levels": {"0": 0.5}}]))
    # demes that do not mix keep lineages together: a deme read counts against fine
    assert _verdicts(deme, JOINT_STATEMENTS, _with(demes, deme)) == dict(
        **{"ignorable_genotype": V, "no_selection_on_segregation": H, "no_structure.broad": V,
           "no_structure.fine": V, "ignorable_phenotype": NA})
    assert _verdicts(deme, JOINT_STATEMENTS, _with(panmictic, deme)) == dict(
        **{"ignorable_genotype": H, "no_selection_on_segregation": H, "no_structure.broad": H,
           "no_structure.fine": H, "ignorable_phenotype": NA})
    env = [{"name": "y", "components": [{"kind": "group", "name": "deme_env", "by": "deme",
                                         "var": 0.2}, NOISE]}]
    assert _v("joint.ignorable_phenotype", _with(panmictic, deme, env)) == V
    by_year = _design(ELIGIBLE, _drawn(terms=[{"on": "birth_year", "slope": 0.1}]))
    assert _v("joint.ignorable_phenotype", _with(demes, by_year, env)) == H


def test_joint_statements_need_a_population():
    with pytest.raises(pr.PredicateError, match="reads the population"):
        pr.evaluate({"named": "joint.no_structure.fine"}, _alone(_design(ELIGIBLE)))


def test_card_fit_section_reads_the_fit_record():
    from popstatgensim import profiles
    from popstatgensim.profiles.cards import fit_summary

    sim = profiles.simulation("simulation:ukb_like@3")
    lines = fit_summary(sim)
    text = "\n".join(lines)
    assert "fits/ukb_like/3.json" in text
    for k in sim.fit_record().knobs:
        if k["level"] in ("inner", "outer", "secant"):
            assert f"`{k['name']}`" in text
    assert "Superseded results kept for comparison: `uniform_new`." in text
    assert "## Fit\n\nRecord " in profiles.card("simulation:ukb_like@3")
    assert fit_summary(profiles.ascertainment("ascertainment:ukb_like@3")) is None
