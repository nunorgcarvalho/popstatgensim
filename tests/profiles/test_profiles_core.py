"""The profiles core (P1): references, the registry and defaults, digests and integrity,
population/ascertainment/simulation profiles on toy families, the requirements matcher, target
sets and build records."""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import yaml

from helpers.profile_toys import (GENOME, population_doc, simulation_doc, targets_doc,
                                  window_doc, write_root)
from popstatgensim import profiles
from popstatgensim.cohort import sample_cohort
from popstatgensim.cohort.sampling import SampledCohort
from popstatgensim.profiles import (Compatibility, IncompatibleError, ProfileError, Ref,
                                    Registry, register_statistic)
from popstatgensim.profiles.requirements import match, observe

pytestmark = pytest.mark.filterwarnings("ignore")


def _root(tmp_path, docs=None, defaults=None, name="root"):
    docs = [population_doc(), window_doc(), simulation_doc(), targets_doc()] \
        if docs is None else docs
    return write_root(tmp_path / name, docs, defaults)


@pytest.fixture
def reg(tmp_path):
    return Registry([_root(tmp_path)], package=False)


@pytest.fixture(scope="module")
def toy_pop(tmp_path_factory):
    """One built toy population (cheap, shared)."""
    root = write_root(tmp_path_factory.mktemp("pop"), [population_doc(), window_doc(),
                                                      simulation_doc(), targets_doc()])
    reg = Registry([root], package=False)
    return reg.population("toy_pop@1").build(200, seed=3)


# -- references -----------------------------------------------------------------------------------

def test_ref_parse_and_write():
    r = Ref.parse("simulation:ukb_like@3")
    assert (r.kind, r.name, r.version) == ("simulation", "ukb_like", 3)
    assert str(r) == "simulation:ukb_like@3" and r.pinned
    assert str(Ref.parse("ukb_like", "ascertainment")) == "ascertainment:ukb_like"
    assert str(Ref.parse("uk_1900_1970@3", "population")) == "population:uk_1900_1970@3"
    assert Ref.parse("ukb_like@2", "simulation").at(3) == Ref("simulation", "ukb_like", 3)


@pytest.mark.parametrize("text, kind, msg", [
    ("ukb_like@3", None, "names no kind"),
    ("simulation:ukb_like@3", "ascertainment", "simulation reference where a ascertainment"),
    ("cohort:ukb_like", None, "unknown profile kind"),
    ("simulation:UKB@3", None, "cannot read"),
    ("simulation:ukb@0", None, "cannot read|version"),
])
def test_ref_errors(text, kind, msg):
    with pytest.raises(ProfileError, match=msg):
        Ref.parse(text, kind)


# -- registry -------------------------------------------------------------------------------------

def test_registry_lists_and_resolves(tmp_path):
    root = _root(tmp_path, [population_doc(1, status="released"), population_doc(2),
                            population_doc(3, status="retired"), window_doc(), targets_doc()],
                 defaults={"population": {"toy_pop": 1}})
    reg = Registry([root], package=False)
    rows = {(r["kind"], r["name"]): r for r in reg.list()}
    assert rows[("population", "toy_pop")]["versions"] == [1, 2]          # retired hidden
    assert rows[("population", "toy_pop")]["default"] == 1
    assert reg.list("population", include_retired=True)[0]["status"] == {
        1: "released", 2: "draft", 3: "retired"}
    assert reg.resolve("toy_pop", "population") == Ref("population", "toy_pop", 1)
    assert reg.resolve("population:toy_pop@2") == Ref("population", "toy_pop", 2)
    with pytest.raises(ProfileError, match="has no default version; name one of @1"):
        reg.resolve("toy_asc", "ascertainment")
    with pytest.raises(ProfileError, match="did you mean 'population:toy_pop'"):
        reg.resolve("toy_pops", "population")
    with pytest.raises(ProfileError, match="does not exist; versions: @1, @2, @3"):
        reg.resolve("population:toy_pop@9")
    # kinds are separate name spaces (D-0125): the same name in two kinds
    root2 = _root(tmp_path, [population_doc(), window_doc(), simulation_doc(), targets_doc()],
                  name="r2")
    reg2 = Registry([root2], package=False)
    assert reg2.get("ascertainment:toy_asc@1").kind == "ascertainment"
    assert reg2.get("simulation:toy_asc@1").kind == "simulation"


def test_registry_validate_finds_problems(tmp_path):
    root = _root(tmp_path, [population_doc(), window_doc(), targets_doc()],
                 defaults={"population": {"toy_pop": 1}, "ascertainment": {"toy_asc": 4}})
    problems = Registry([root], package=False).validate(raise_on_problem=False)
    text = "\n".join(problems)
    assert "only a released version can be a default" in text
    assert "ascertainment:toy_asc -> @4: no such version" in text
    assert "statistics not registered: toy_counts, toy_size" in text
    with pytest.raises(ProfileError, match="profile registry problems"):
        Registry([root], package=False).validate()


def test_registry_rejects_bad_files(tmp_path):
    a = _root(tmp_path, [population_doc()], name="a")
    b = _root(tmp_path, [population_doc()], name="b")
    with pytest.raises(ProfileError, match="defined twice"):
        Registry([a, b], package=False)
    # the profile block must agree with the path
    c = _root(tmp_path, [population_doc()], name="c")
    os.rename(os.path.join(c, "population", "toy_pop", "1.yaml"),
              os.path.join(c, "population", "toy_pop", "2.yaml"))
    with pytest.raises(ProfileError, match="its profile block says population:toy_pop@1"):
        Registry([c], package=False).get("population:toy_pop@2")
    d = _root(tmp_path, [population_doc(colour="red")], name="d")
    with pytest.raises(ProfileError, match="unknown keys \\['colour'\\]"):
        Registry([d], package=False).get("population:toy_pop@1")
    e = _root(tmp_path, [population_doc(family="nope")], name="e")
    with pytest.raises(ProfileError, match="unknown PopulationFamily 'nope'"):
        Registry([e], package=False).get("population:toy_pop@1")
    f = _root(tmp_path, [population_doc(params={"m": "lots"})], name="f")
    with pytest.raises(ProfileError, match="params"):
        Registry([f], package=False).get("population:toy_pop@1")


def test_later_root_moves_a_default(tmp_path):
    a = _root(tmp_path, [population_doc(1, status="released"), population_doc(2, status="released")],
              defaults={"population": {"toy_pop": 1}}, name="a")
    b = tmp_path / "b"
    b.mkdir()
    (b / "registry.yaml").write_text("defaults: {population: {toy_pop: 2}}\n")
    assert Registry([a, str(b)], package=False).default("population", "toy_pop") == 2


def test_package_registry_is_valid():
    profiles.registry().validate()


# -- digests and integrity ------------------------------------------------------------------------

def test_digest_covers_content_not_bookkeeping(tmp_path):
    base = Registry([_root(tmp_path, name="a")], package=False).population("toy_pop@1").digest
    doc = population_doc()
    doc["profile"]["description"] = "another text"
    doc["provenance"] = {"note": "edited"}
    doc["targets"] = []
    assert Registry([_root(tmp_path, [doc], name="b")], package=False) \
        .population("toy_pop@1").digest == base
    changed = population_doc(params={"m": 0.2})
    assert Registry([_root(tmp_path, [changed], name="c")], package=False) \
        .population("toy_pop@1").digest != base
    # a parameter written at its default value is still part of the identity: written 0.0
    same = population_doc(params={"twins_mz": 0.0})
    assert Registry([_root(tmp_path, [same], name="d")], package=False) \
        .population("toy_pop@1").digest != base


def _released(tmp_path, name, **edit):
    """A released toy population whose recorded digest is its own."""
    draft = Registry([_root(tmp_path, [population_doc()], name=name + "_d")], package=False)
    doc = population_doc(status="released", behavior=1,
                         digest=draft.population("toy_pop@1").digest)
    for k, v in edit.items():
        doc[k] = v
    return Registry([_root(tmp_path, [doc], name=name)], package=False)


def test_released_versions_are_frozen(tmp_path):
    ok = _released(tmp_path, "ok")
    p = ok.population("toy_pop@1")
    assert p.problems() == []
    # an edited released version is refused at use
    bad = _released(tmp_path, "bad", params={"generations": 3, "m": 0.3, "family_moves": 0.5})
    pb = bad.population("toy_pop@1")
    assert "content changed since release" in pb.problems()[0]
    with pytest.raises(ProfileError, match="cannot be used: its content changed"):
        pb.spec(200, seed=1)
    assert any("content changed" in x for x in bad.validate(raise_on_problem=False))
    # a released version without behavior or digest
    nob = population_doc(status="released")
    pn = Registry([_root(tmp_path, [nob], name="nob")], package=False).population("toy_pop@1")
    assert {"a released or retired version must pin 'behavior'",
            "a released or retired version must record its 'digest'"} <= set(pn.problems())


def test_behavior_bump_refuses_released_but_notes_draft(tmp_path, monkeypatch):
    from helpers.profile_toys import ToyGrid

    rel = _released(tmp_path, "rel").population("toy_pop@1")
    monkeypatch.setattr(ToyGrid, "behavior", 2)
    with pytest.raises(ProfileError, match="is at behavior 2, the version was made with 1"):
        rel.spec(200, seed=1)
    draft = Registry([_root(tmp_path, [population_doc(behavior=1)], name="dr")],
                     package=False).population("toy_pop@1")
    ps = draft.spec(200, seed=1)
    assert ps.seed.value == 1


# -- population profiles --------------------------------------------------------------------------

def test_population_build_and_record(reg, tmp_path):
    P = reg.population("toy_pop@1")
    ps = P.spec(200, seed=7)
    assert ps.seed.value == 7 and ps.schedule[0].generations == 3
    assert ps.genome.to_dict()["n_sites"] == GENOME["n_sites"]
    pop = P.build(200, seed=7)
    assert pop.n_generations == 4 and pop.seed == 7
    rec = profiles.build_record(pop)
    assert rec["profile"] == "population:toy_pop@1" and rec["digest"] == P.digest
    assert rec["size"] == {"n_per_generation": 200, "unit": "per_generation",
                           "fitted_at": [200], "valid": [100, 1000], "inside": True}
    assert rec["seeds"]["population"] == 7 and rec["slots"] == {"genome": "default",
                                                                "traits": "default"}
    assert rec["behavior"] == {"toy_grid": 1}
    assert any("is a draft" in n for n in rec["notes"])
    # the record is saved with the population
    pop.save(tmp_path / "pop")
    from popstatgensim.simulation import Population

    assert profiles.build_record(Population.load(tmp_path / "pop")) == rec
    # the spec stays the complete spec: from_spec rebuilds the same population
    again = Population.from_spec(pop.spec())
    assert np.array_equal(np.asarray(again.individuals.mother), np.asarray(pop.individuals.mother))


def test_population_seed_size_and_slots(reg):
    P = reg.population("toy_pop@1")
    rec = profiles.build_record(P.build(2000, seed=None, run=False))
    assert isinstance(rec["seeds"]["seed"], int)
    assert rec["size"]["inside"] is False
    assert any("outside the range 100-1000" in n for n in rec["notes"])
    assert any("without running" in n for n in rec["notes"])
    genome = dict(GENOME, morgans=4.0)
    rec = profiles.build_record(P.build(200, seed=1, run=False, genome=genome))
    assert rec["slots"]["genome"] == "given"
    assert any("map_length is 4.0 instead of 2.0" in n for n in rec["notes"])
    # a slot that changes no fit-relevant aspect is not noted
    rec = profiles.build_record(P.build(200, seed=1, run=False, genome=dict(GENOME, n_sites=300)))
    assert not any("map_length" in n for n in rec["notes"])
    with pytest.raises(ProfileError, match="unknown slots \\['founders'\\]"):
        P.spec(200, seed=1, founders={})
    with pytest.raises(ProfileError, match="n_per_generation must be an integer"):
        P.spec(1.5, seed=1)


def test_modify_overrides_and_use(reg):
    P = reg.population("toy_pop@1")
    P2 = P.modify(family_moves=None)
    assert P2.modified and P2.label == "population:toy_pop@1+mods"
    assert P2.overrides == {"family_moves": None} and P.overrides == {}
    assert P2.digest != P.digest
    P3 = P.modify(twins_mz=0.01)                  # not fixed by the version: a use parameter
    assert not P3.modified and P3.use == {"twins_mz": 0.01} and P3.digest != P.digest
    assert P2.modify(family_moves=0.5).overrides == {}          # back to the fitted value
    assert P2.modify(family_moves=0.5).digest == P.digest
    rec = profiles.build_record(P2.build(200, seed=1, run=False))
    assert rec["profile"] == "population:toy_pop@1+mods"
    assert rec["overrides"] == {"family_moves": None}
    with pytest.raises(ProfileError, match="unknown parameters \\['colour'\\]"):
        P.modify(colour=1)
    with pytest.raises(ProfileError, match="generations"):
        P.modify(generations=0)
    assert reg.population("toy_pop@1", m=0.3).overrides == {"m": 0.3}


def test_datasets_are_part_of_identity(tmp_path):
    arrays = tmp_path / "data" / "arrays"
    arrays.mkdir(parents=True)
    np.savez(arrays / "toy_density.npz", w=np.array([1.0, 2.0, 3.0, 4.0]))
    from popstatgensim.profiles.data import file_sha256

    sha = file_sha256(arrays / "toy_density.npz")
    (arrays / "toy_density.yaml").write_text(yaml.safe_dump(
        {"sha256": sha, "provenance": {"source": "made up"}}))
    write_root(tmp_path / "data", [population_doc(params={"density": "toy_density"})])
    reg = Registry([str(tmp_path / "data")], package=False)
    P = reg.population("toy_pop@1")
    assert P.data["density"].sha256 == sha
    assert set(P.data["density"].load()) == {"w"}
    assert "gb_1975_20km" in reg.datasets                # the population grids are datasets
    d0 = P.digest
    np.savez(arrays / "toy_density.npz", w=np.array([9.0, 2.0, 3.0, 4.0]))
    sha2 = file_sha256(arrays / "toy_density.npz")
    (arrays / "toy_density.yaml").write_text(yaml.safe_dump({"sha256": sha2}))
    assert Registry([str(tmp_path / "data")], package=False).population("toy_pop@1").digest != d0
    (arrays / "toy_density.yaml").write_text(yaml.safe_dump({"sha256": sha}))
    with pytest.raises(ProfileError, match="the file was changed"):
        Registry([str(tmp_path / "data")], package=False).dataset("toy_density").load()
    bad = write_root(tmp_path / "bad", [population_doc(params={"density": "nowhere"})])
    with pytest.raises(ProfileError, match="names dataset 'nowhere', which is not registered"):
        Registry([bad], package=False).population("toy_pop@1")


# -- requirements ---------------------------------------------------------------------------------

def _levels(rep: Compatibility) -> dict:
    return {f.feature: f.level for f in rep.findings}


def test_matcher_levels():
    prov = {"birth_years": {"range": [1900, 1960]}, "sex": True,
            "positions": {"frame": "bng_km", "at": ["birth", "home"]}, "pedigree_depth": 3}
    req = {"birth_years": {"covering": [1937, 1970]}, "sex": True, "twins": "optional",
           "positions": {"frame": "bng_km", "at": "home"}, "pedigree_depth": 4}
    rep = match(req, prov)
    assert _levels(rep) == {"birth_years": "soft", "sex": "ok", "twins": "soft",
                            "positions": "ok", "pedigree_depth": "soft"}
    assert rep.ok
    rep = match({"positions": {"frame": "utm_km", "at": "home"}}, prov)
    assert not rep.ok and "frame 'bng_km', the design needs 'utm_km'" in rep.hard[0].reason
    rep = match({"positions": {"frame": "bng_km", "at": "residence"}}, prov)
    assert "positions at residence are not provided" in rep.hard[0].reason
    assert not match({"positions": {"at": "home"}}, {}).ok
    assert not match({"birth_years": {"covering": [1980, 1990]}}, prov).ok
    assert not match({"twins": True}, prov).ok
    with pytest.raises(IncompatibleError, match="cannot be drawn") as e:
        match({"twins": True}, prov, against="population:x@1").raise_if_hard()
    assert e.value.report.against == "population:x@1"
    # a built population has no recorded frame: soft
    rep = match({"positions": {"frame": "bng_km", "at": "home"}},
                {"positions": {"frame": None, "at": ["home"]}})
    assert _levels(rep) == {"positions": "soft"}


def test_vocabulary_is_checked(tmp_path):
    bad = population_doc(provides={"birth_years": {"from": 1900}})
    with pytest.raises(ProfileError, match="provides.birth_years"):
        Registry([_root(tmp_path, [bad], name="a")], package=False).population("toy_pop@1")
    bad = window_doc(requires={"eye_colour": True})
    with pytest.raises(ProfileError, match="unknown feature 'eye_colour'"):
        Registry([_root(tmp_path, [population_doc(), bad], name="b")], package=False) \
            .ascertainment("toy_asc@1")


def test_observe_reads_a_built_population(toy_pop):
    seen = observe(toy_pop)
    assert seen["sex"] is True and seen["pedigree_depth"] == 3
    lo, hi = seen["birth_years"]["range"]
    assert lo < hi
    # residence: home after the structure's later move (none here, so the home)
    assert seen["positions"] == {"frame": None, "at": ["birth", "home", "residence"]}
    assert "twins" not in seen


# -- ascertainment profiles -----------------------------------------------------------------------

def test_ascertainment_check_and_sample(reg, toy_pop):
    A = reg.ascertainment("toy_asc@1")
    rep = A.check(toy_pop)
    assert rep.against == "population:toy_pop@1" and rep.ok
    assert A.check(reg.population("toy_pop@1")).ok
    sc = A.sample(toy_pop, seed=1)
    assert isinstance(sc, SampledCohort) and sc.cohort.n > 0
    rec = sc.profile_build
    assert rec["profile"] == "ascertainment:toy_asc@1" and rec["mode"] == "fitted"
    assert rec["seeds"]["sampling"] == 1
    assert rec["compatibility"]["ok"] and any("optional twins" in n for n in rec["notes"])
    # the same seed draws the same members
    again = A.sample(toy_pop, seed=1)
    assert np.array_equal(sc.result.members, again.result.members)
    # transport (D-0127): the same knobs on a population it was not fitted on
    other = reg.population("toy_pop@1").modify(m=0.3).build(200, seed=4)
    tr = A.sample(other, seed=1).profile_build
    assert tr["mode"] == "transport"
    assert any("transported" in n and "population:toy_pop@1+mods" in n for n in tr["notes"])


def test_ascertainment_on_an_ad_hoc_population(reg, toy_pop):
    from popstatgensim.simulation import Population

    adhoc = Population.from_spec(toy_pop.spec())                  # no build record
    A = reg.ascertainment("toy_asc@1")
    assert A.check(adhoc).against == "observed"
    rec = A.sample(adhoc, seed=1).profile_build
    assert rec["mode"] == "transport" and "an ad hoc population" in " ".join(rec["notes"])


def test_hard_mismatch_refuses(tmp_path, toy_pop):
    need = window_doc(requires={"positions": {"frame": "toy_km", "at": "residence"}})
    reg = Registry([_root(tmp_path, [population_doc(), need], name="a")], package=False)
    with pytest.raises(IncompatibleError, match="positions at residence are not provided"):
        reg.ascertainment("toy_asc@1").sample(toy_pop, seed=1)


def test_free_parameters_given_at_use(tmp_path, toy_pop):
    generic = window_doc(name="toy_uniform", params={"window": [1950, 1990]}, fitted_on=None)
    reg = Registry([_root(tmp_path, [population_doc(), generic])], package=False)
    U = reg.ascertainment("toy_uniform@1")
    assert U.free == ("fraction",)
    assert U.digest                                      # the version itself has a digest
    with pytest.raises(ProfileError, match="needs the parameters fraction at use"):
        U.design()
    U2 = reg.ascertainment("toy_uniform@1", fraction=0.2)
    assert U2.use == {"fraction": 0.2} and not U2.modified and U2.digest != U.digest
    rec = U2.sample(toy_pop, seed=1).profile_build
    assert rec["use"] == {"fraction": 0.2} and rec["mode"] == "unfitted"


def test_sample_cohort_accepts_profiles(reg, toy_pop, tmp_path):
    A = reg.ascertainment("toy_asc@1")
    direct = A.sample(toy_pop, seed=2)
    via = sample_cohort(toy_pop, A, seed=2)
    with profiles.use_registry(reg):
        by_ref = sample_cohort(toy_pop, "ascertainment:toy_asc@1", seed=2)
    for sc in (via, by_ref):
        assert np.array_equal(sc.result.members, direct.result.members)
        assert sc.profile_build["profile"] == "ascertainment:toy_asc@1"
    # the cohort's record is saved and read back with it
    direct.save(tmp_path / "c.npz")
    back = SampledCohort.load(tmp_path / "c.npz", toy_pop)
    assert back.profile_build == direct.profile_build
    assert profiles.build_record(back)["cohort"] == direct.profile_build
    # and a design drawn without a profile has none
    plain = sample_cohort(toy_pop, A.design(), seed=2)
    assert plain.profile_build is None
    assert np.array_equal(plain.result.members, direct.result.members)


# -- simulation profiles --------------------------------------------------------------------------

def test_simulation_cohort(reg):
    S = reg.simulation("toy_asc@1")
    assert S.population_size(50) == 200 and S.population_size(49) == 196
    sc = S.cohort(50, seed=11)
    both = profiles.build_record(sc)
    pop_rec, coh_rec = both["population"], both["cohort"]
    seeds = profiles.derive_seeds(11)
    assert coh_rec["seeds"] == {"seed": 11, **seeds} == pop_rec["seeds"]
    assert sc.cohort.pop.seed == seeds["population"]
    assert pop_rec["profile"] == coh_rec["profile"] == "simulation:toy_asc@1"
    assert coh_rec["parts"]["population"] == {"ref": "population:toy_pop@1",
                                             "digest": reg.population("toy_pop@1").digest}
    assert coh_rec["mode"] == "fitted"
    assert pop_rec["size"]["n_cohort"] == 50 and pop_rec["size"]["n_per_generation"] == 200
    assert coh_rec["behavior"] == {"toy_grid": 1, "toy_window": 1}
    again = S.cohort(50, seed=11)
    assert np.array_equal(sc.result.members, again.result.members)
    # explicit seeds replace the derived ones
    sc2 = S.cohort(50, population_seed=5, sampling_seed=6)
    assert profiles.build_record(sc2)["cohort"]["seeds"] == {"seed": None, "population": 5,
                                                             "sampling": 6}
    pop = S.population(50, seed=11, run=False)
    assert pop.n_generations == 1
    with pytest.raises(ProfileError, match="slots or skip given together with pop="):
        S.cohort(50, seed=1, pop=pop, genome=GENOME)


def test_simulation_overrides_and_parts(tmp_path):
    doc = simulation_doc(overrides={"ascertainment": {"fraction": 0.4}})
    reg = Registry([_root(tmp_path, [population_doc(), window_doc(), doc, targets_doc()])],
                   package=False)
    S = reg.simulation("toy_asc@1")
    assert S.ascertainment_profile.overrides == {"fraction": 0.4}
    assert S.ascertainment_profile.label == "ascertainment:toy_asc@1+mods"
    assert not S.modified                      # the refit is the simulation profile's own
    S2 = S.modify(population={"m": 0.2})
    assert S2.modified and S2.label == "simulation:toy_asc@1+mods" and S2.digest != S.digest
    assert S.check().ok
    bad = window_doc(requires={"twins": True})
    reg2 = Registry([_root(tmp_path, [population_doc(), bad, simulation_doc(), targets_doc()],
                           name="r2")], package=False)
    assert any("parts incompatible: twins" in p for p in reg2.validate(raise_on_problem=False))
    unpinned = simulation_doc(population="population:toy_pop")
    reg3 = Registry([_root(tmp_path, [population_doc(), window_doc(), unpinned], name="r3")],
                    package=False)
    with pytest.raises(ProfileError, match="population must name a version"):
        reg3.simulation("toy_asc@1")


def test_default_registry_functions(reg):
    with profiles.use_registry(reg):
        assert profiles.registry() is reg
        assert profiles.population("toy_pop@1") is reg.population("toy_pop@1")
        assert profiles.get("simulation:toy_asc@1").kind == "simulation"
        assert [r["name"] for r in profiles.list("population")] == ["toy_pop"]
    assert profiles.registry() is not reg


# -- targets --------------------------------------------------------------------------------------

def test_target_sets(reg, toy_pop):
    T = reg.targets("toy_targets@1")
    assert len(T) == 2 and T["female"].use == "check" and T["size"].value == 50.0
    assert T.unknown_statistics() == ["toy_counts", "toy_size"]

    @register_statistic("toy_size", "cohort")
    def _size(cohort):
        return float(cohort.n)

    @register_statistic("toy_counts", "cohort")
    def _counts(cohort):
        sex = np.asarray(cohort.pop.individuals.sex)[cohort.idx]
        return {"female": float((sex == 0).sum()), "male": float((sex == 1).sum())}

    try:
        assert T.unknown_statistics() == []
        sc = reg.ascertainment("toy_asc@1").sample(toy_pop, seed=1)
        got = T.evaluate(sc.cohort)
        assert got["size"] == sc.cohort.n
        rows = {r["target"]: r for r in T.compare(got)}
        assert rows["size"]["ratio"] == pytest.approx(sc.cohort.n / 50)
        assert set(T.evaluate(sc.cohort, use="fit")) == {"size"}
    finally:
        from popstatgensim.profiles.targets import STATISTICS

        STATISTICS.pop("toy_size", None)
        STATISTICS.pop("toy_counts", None)


@pytest.mark.parametrize("edit, msg", [
    ({"entries": [{"name": "a", "statistic": "s", "value": 1},
                  {"name": "a", "statistic": "s", "value": 2}]}, "target names repeat: a"),
    ({"entries": [{"name": "a", "statistic": "s", "value": "many"}]}, "a target value is a number"),
    ({"entries": [{"name": "a", "statistic": "s", "value": 1, "level": "planet"}]}, "entries\\[0\\]"),
])
def test_target_set_errors(tmp_path, edit, msg):
    reg = Registry([_root(tmp_path, [targets_doc(**edit)])], package=False)
    with pytest.raises(ProfileError, match=msg):
        reg.targets("toy_targets@1")


def test_seeds_and_sizes():
    a, b = profiles.derive_seeds(1), profiles.derive_seeds(2)
    assert a == profiles.derive_seeds(1) and a != b and a["population"] != a["sampling"]
    assert profiles.size_from_yield(20_000, 0.0189) % 2 == 0
    with pytest.raises(ValueError):
        profiles.size_from_yield(0, 0.1)
