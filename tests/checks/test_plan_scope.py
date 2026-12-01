"""Scope tests: the in-force timeline of psgw inventory section 2.2, from a fixture."""
import ast
import json
import math
from pathlib import Path

import pytest

from popstatgensim.checks.core import plan as planmod
from popstatgensim.checks.core import records as recmod
from popstatgensim.checks.core.plan import (
    Anchor, Assumption, Claim, ConditionalEnd, End, Plan, Scenario, Symbol,
)

FIX = json.loads((Path(__file__).parent / "fixtures" / "psgw_v2_timeline.json").read_text())
START = {r["id"]: r["start"] for r in FIX}


def A(pos, kind="box", value="x"):
    return Anchor(kind, value, pos=pos)


def build(conventions=None, with_conditionals=True):
    """The 34 boxes (plus the temporary two-variant assumption) at their line numbers."""
    plan = Plan(conventions={"breaks": "in_force", **(conventions or {})})
    for r in FIX:
        ends = End()
        if "ends" in r:
            e = r["ends"]
            ends = End(e["kind"], A(e["position"]) if "position" in e else None, e.get("id"))
        cond = []
        if with_conditionals and "breaks_at" in r:
            cond.append(ConditionalEnd({"breaks": "revokes"}, End("revoked_at", A(r["breaks_at"]))))
        if with_conditionals and "section_end" in r:
            cond.append(ConditionalEnd({"well_behaved_scope": "section"}, End("until", A(r["section_end"]))))
        plan.assumptions.append(Assumption(r["id"], A(r["start"], value=r["id"]), kind=r["kind"],
                                           ends=ends, conditional_ends=cond))
    return plan


def ids(assumptions):
    return {a.id for a in assumptions}


def expected_default(line):
    """The inventory's rule, restated independently of the implementation."""
    out = set()
    for r in FIX:
        end = math.inf
        if r["id"] == "No-mutation":
            end = START["No-recent-mutation"]
        elif "ends" in r and "position" in r["ends"]:
            end = r["ends"]["position"]
        if r["start"] < line < end:
            out.add(r["id"])
    return out


def test_fixture_has_34_boxes_plus_temporary():
    assert len(FIX) == 35 and sum(r["kind"] == "approximation" for r in FIX) == 3


@pytest.mark.parametrize("line", [100, 300, 550, 600, 697, 699, 960, 1182, 1190, 1469, 1471, 1475,
                                  1500, 1550, 1583, 1585, 1587, 1600, 1700, 2048])
def test_default_timeline_matches_rule(line):
    assert ids(build().in_force_at(line)) == expected_default(line)


def test_hand_checked_points():
    p = build()
    at_1182 = ids(p.in_force_at(1182))
    assert len(at_1182) == 20            # A1-A21 minus the replaced A13
    assert {"Random-mating", "Unrelated-mates", "Max-MRCAs", "No-recent-mutation"} <= at_1182
    assert "No-mutation" not in at_1182 and "Large-Ne" not in at_1182
    assert ids(p.in_force_at(600)) >= {"No-mutation"} and "No-recent-mutation" not in ids(p.in_force_at(600))
    at_1700 = ids(p.in_force_at(1700))
    assert len(at_1700) == 32            # all 34 except A13 (replaced) and A21 (revoked)
    assert "Random-mating" not in at_1700 and "Primary-AM" in at_1700 and "Two-variants" not in at_1700
    assert "Two-variants" in ids(p.in_force_at(1550))


def test_replaced_vs_revoked_boundaries():
    p = build()
    assert "Random-mating" in ids(p.in_force_at(1469)) and "Random-mating" not in ids(p.in_force_at(1471))
    assert "No-mutation" in ids(p.in_force_at(697)) and "No-mutation" not in ids(p.in_force_at(699))
    assert p.interval(p.assumption("No-mutation")) == (549, 698)
    assert p.interval(p.assumption("Large-Ne"))[1] == math.inf


def test_in_force_is_document_ordered():
    got = [a.start for a in build().in_force_at(1700)]
    assert got == sorted(got)


def test_breaks_is_data_not_code():
    default = build()
    revokes = build({"breaks": "revokes"})
    for aid in ("GE-indep-across", "GE-joint-indep-across", "Env-indep"):
        assert aid in ids(default.in_force_at(1700))
        assert aid not in ids(revokes.in_force_at(1700))
    assert "GE-indep-across" in ids(revokes.in_force_at(1583))
    assert "Env-indep" in ids(revokes.in_force_at(1585)) and "Env-indep" not in ids(revokes.in_force_at(1587))
    # the other boxes are unaffected
    assert ids(default.in_force_at(1700)) - ids(revokes.in_force_at(1700)) == {
        "GE-indep-across", "GE-joint-indep-across", "Env-indep"}


def test_well_behaved_scope_is_data_not_code():
    doc = build()
    sec = build({"well_behaved_scope": "section"})
    assert {"Unrelated-mates", "Max-MRCAs"} <= ids(doc.in_force_at(1182))
    assert not {"Unrelated-mates", "Max-MRCAs"} & ids(sec.in_force_at(1182))
    assert {"Unrelated-mates", "Max-MRCAs"} <= ids(sec.in_force_at(1000))


def test_both_rulings_together_and_unmatched_conditional_is_ignored():
    both = build({"breaks": "revokes", "well_behaved_scope": "section"})
    assert len(both.in_force_at(1700)) == 32 - 3 - 2
    # a convention value that matches no conditional keeps the plain rule
    odd = build({"breaks": "something_else"})
    assert ids(odd.in_force_at(1700)) == ids(build().in_force_at(1700))


def test_scope_as_of():
    p = build()
    c = Claim("app-claim", A(1900, "label", "app"), scope_as_of=A(1300))
    p.claims.append(c)
    assert "Random-mating" in ids(p.in_force_for(c)) and "Primary-AM" not in ids(p.in_force_for(c))
    plain = Claim("late", A(1900, "label", "late"))
    assert "Random-mating" not in ids(p.in_force_for(plain))
    assert ids(p.in_force_for("app-claim")) == ids(p.in_force_for(c))


def test_excluded_assumption_never_in_force():
    p = build()
    p.assumption("Large-Ne").excluded = True
    assert "Large-Ne" not in ids(p.in_force_at(1700))


def test_unresolved_position_is_an_error_and_resolution_works():
    p = Plan(assumptions=[Assumption("a", Anchor("box", "a")),
                          Assumption("b", Anchor("box", "b"), ends=End("until", Anchor("quote", "q")))])
    with pytest.raises(ValueError):
        p.in_force_at(5)
    p.resolve_positions({"box:a": 1, "box:b": 2, "quote:q": 9})
    assert ids(p.in_force_at(5)) == {"a", "b"} and ids(p.in_force_at(10)) == {"a"}
    with pytest.raises(KeyError):
        Plan(assumptions=[Assumption("a", Anchor("box", "a"))]).resolve_positions({})


def test_validation_problems():
    p = build()
    assert p.validate() == []
    p.assumptions.append(Assumption("bad", A(5), ends=End("replaced_by", id="ghost")))
    assert any("ghost" in e for e in p.validate())
    q = Plan(assumptions=[Assumption("a", A(10), ends=End("until", A(4)))])
    assert any("not after its start" in e for e in q.validate())
    r = Plan(assumptions=[Assumption("a", A(1), justifies=["zz"])], claims=[Claim("c", A(2), rests_on=["yy"], scenarios=["s"])])
    msgs = " ".join(r.validate())
    assert "zz" in msgs and "yy" in msgs and "'s'" in msgs
    with pytest.raises(ValueError):
        r.to_dict()


def test_constructor_validation():
    with pytest.raises(ValueError):
        End("until")
    with pytest.raises(ValueError):
        End("replaced_by")
    with pytest.raises(ValueError):
        Assumption("a", A(1), kind="weird")
    with pytest.raises(ValueError):
        Claim("c", A(1), relation="~")
    with pytest.raises(ValueError):
        ConditionalEnd.from_dict({"when": {}, "ends": {"kind": "never"}})


def full_plan(conventions=None):
    p = build(conventions)
    p.scenarios["rm"] = Scenario("rm", "simulation", {"toy": {"n": 10}, "full": {"n": 1000}}, 4)
    p.scenarios["fig"] = Scenario("fig", "pedigree", spec={"schema": "psgs.pedigree/1", "individuals": []})
    p.symbols.append(Symbol("V_A", r"\VAt", {"t": "generation"}, {"psgs": "var(g)", "pathmgr": {"symbol": "V_A"}}, {"generation": "t"}))
    expr = {"type": "stat", "stat": "var", "args": [{"type": "sym", "id": "g"}]}
    p.claims.append(Claim("eq:var", A(1250, "label", "eq:var"), "=", expr, {"type": "num", "value": 1}, {"t": "generations"},
                          ["rm"], ["Large-Ne"], ["simulation", "symbolic"], tolerance={"abs": 0.01}, options={"aggregate": "each"}))
    p.claims.append(Claim("eq:late", A(1600, "label", "eq:late"), scope_as_of=A(1300), status="todo", reason="later"))
    p.assumption("Primary-AM").expect = {"rm": "violated"}
    p.assumption("Large-Ne").justifies = ["Random-mates-unrelated"]
    p.assumption("Large-Ne").checks = {"sensitivity": {"parameter": {"n": [1, 2]}}}
    p.document = {"tex": "x.tex", "digest": "abc"}
    p.tolerance = {"z": 3}
    return p


@pytest.mark.parametrize("conv", [None, {"breaks": "revokes", "well_behaved_scope": "section"}])
def test_plan_json_round_trip(conv):
    p = full_plan(conv)
    d = json.loads(p.to_json())
    assert d["schema"] == "psgs.plan/1"
    q = Plan.from_json(p.to_json())
    assert q.to_dict() == p.to_dict()
    # the written in_force equals a recomputation by the reader
    for it in d["items"]:
        again = q.in_force_for(it["label"])
        assert [x["id"] for x in it["in_force"]] == [a.id for a in again]


def test_plan_json_shape():
    d = full_plan().to_dict()
    pos = [it["position"] for it in d["items"]]
    assert pos == sorted(pos)
    assert {it["kind"] for it in d["items"]} == {"claim", "assumption"}
    claim = next(i for i in d["items"] if i["label"] == "eq:var")
    assert claim["lhs"]["type"] == "stat" and claim["for"] == {"t": "generations"}
    assert claim["in_force"][0] == {"id": "Additive-phenotype", "status": "active", "except_pairs": []}
    late = next(i for i in d["items"] if i["label"] == "eq:late")
    assert late["position"] == 1600 and late["scope_as_of"] == 1300
    assert "Random-mating" in [x["id"] for x in late["in_force"]]
    nm = next(i for i in d["items"] if i["label"] == "No-mutation")
    assert nm["ends"] == {"kind": "replaced_by", "id": "No-recent-mutation", "position": 698}
    lng = next(i for i in d["items"] if i["label"] == "Large-Ne")
    assert lng["ends"] == {"kind": "never"} and lng["assumption_kind"] == "assumption"
    assert d["conventions"]["breaks"] == "in_force"
    assert d["scenarios"]["rm"]["profiles"]["toy"] == {"n": 10}
    assert d["symbols"][0]["bindings"]["psgs"] == "var(g)"


def test_reader_lenient_on_extra_keys_strict_on_required():
    d = full_plan().to_dict()
    d["future"] = 1
    for it in d["items"]:
        it["extra"] = "x"
    d["items"].append({"kind": "definition", "label": "def:x", "position": 3})
    Plan.from_dict(d)
    d["items"][0].pop("label")
    with pytest.raises(ValueError):
        Plan.from_dict(d)
    with pytest.raises(ValueError):
        Plan.from_dict({"schema": "psgs.plan/0"})


def test_timeline_rows():
    rows = {r["id"]: r for r in build().timeline()}
    assert rows["Random-mating"]["end"] == 1470 and rows["Random-mating"]["end_kind"] == "revoked_at"
    assert rows["Large-Ne"]["end"] is None and rows["Additive-phenotype"]["start"] == 214


PED = {"schema": "psgs.pedigree/1", "individuals": [{"id": "a", "generation": 0}], "matings": []}
PM = {"schema": "pathmgr.path_model/1", "family": "g_level", "stage": "unrolled",
      "pedigree": {"scenario": "fig"}, "mating": {"copath": None}}


def test_scenario_kinds_round_trip_and_spec_for():
    p = Plan()
    p.scenarios["rm"] = Scenario("rm", "simulation", {"toy": {"n": 10}, "full": {"n": 1000}}, 4)
    p.scenarios["fig"] = Scenario("fig", "pedigree", spec=PED, description="d")
    p.scenarios["pm"] = Scenario("pm", "path_model", spec=PM)
    d = json.loads(p.to_json())["scenarios"]
    assert d["fig"] == {"kind": "pedigree", "spec": PED, "description": "d"}
    assert set(d["pm"]) == {"kind", "spec"}
    q = Plan.from_json(p.to_json())
    assert q.scenarios["rm"].spec_for("toy") == {"n": 10} and q.scenarios["rm"].replicates == 4
    assert q.scenarios["fig"].spec_for("toy") == PED == q.scenarios["fig"].spec_for("full")
    assert q.scenarios["pm"].spec_for("full") == PM
    assert q.to_json() == p.to_json()
    with pytest.raises(KeyError):
        q.scenarios["rm"].spec_for("huge")


@pytest.mark.parametrize("kind", ["pedigree", "path_model"])
def test_exact_scenarios_reject_sizes(kind):
    for extra in ({"profiles": {"toy": {}}}, {"replicates": 3}):
        with pytest.raises(ValueError):
            Scenario.from_dict("s", {"kind": kind, "spec": {}, **extra})
    with pytest.raises(ValueError):
        Scenario.from_dict("s", {"kind": kind})
    with pytest.raises(ValueError):
        Scenario("s", kind, replicates=2, spec={})
    with pytest.raises(ValueError):
        Scenario.from_dict("s", {"kind": "simulation", "spec": {}})
    with pytest.raises(ValueError):
        Scenario("s", "bogus")


def test_structural_round_trip_and_validation():
    st = {"fig": {"verdict": "by_construction", "because": ["x"]}, "pm": {"verdict": "assumed", "because": []}}
    p = Plan(assumptions=[Assumption("a", A(1), structural=st, checks={"path_model": "assumed"})],
             scenarios={"fig": Scenario("fig", "pedigree", spec=PED), "pm": Scenario("pm", "path_model", spec=PM)})
    q = Plan.from_json(p.to_json())
    assert q.assumption("a").structural == st and q.assumption("a").checks == {"path_model": "assumed"}
    assert q.to_json() == p.to_json()
    with pytest.raises(ValueError):
        Assumption("b", A(1), structural={"fig": {"verdict": "maybe"}})
    bad = Plan(assumptions=[Assumption("a", A(1), structural=st)])
    assert any("structural names unknown scenario" in e for e in bad.validate())


# -- the user's rulings (D-0032 to D-0036): defaults and partial revocation ---------------------------

def test_defaults_follow_the_rulings():
    from popstatgensim.checks.core.plan import DEFAULT_CONVENTIONS, DEFAULT_TOLERANCE

    assert DEFAULT_CONVENTIONS["breaks"] == "revokes" and DEFAULT_CONVENTIONS["well_behaved_scope"] == "document"
    assert Plan().convention("breaks") == "revokes"
    assert DEFAULT_TOLERANCE == {"z": 3, "exact": {"rel": 0.02}, "approx": {"rel": 0.05},
                                 "correlation": {"abs": 0.01}}
    p = build()
    p.tolerance = {"z": 2}
    assert p.to_dict()["tolerance"] == {**DEFAULT_TOLERANCE, "z": 2}


def partial_plan(conventions=None):
    p = build({"breaks": "revokes", **(conventions or {})}, with_conditionals=False)
    p.relation_sets = {"close": ["full_siblings", "parent_offspring"]}
    env = p.assumption("Env-indep")
    env.partial_ends = [End("revoked_at", A(1586, "quote", "x"), pairs=["mates"], when={"breaks": "revokes"}),
                        End("revoked_at", A(1650, "quote", "y"), pairs=["close", "mates"])]
    return p


def test_partial_ends_shrink_the_domain_by_position():
    p = partial_plan({"breaks": "revokes"})
    env = p.assumption("Env-indep")
    assert p.except_pairs(env, 1500) == [] and p.except_pairs(env, 1586) == []
    assert p.except_pairs(env, 1600) == ["mates"]
    assert p.except_pairs(env, 1700) == ["mates", "full_siblings", "parent_offspring"]   # a union, sets expanded
    # the assumption is still in force everywhere after its partial ends
    assert "Env-indep" in ids(p.in_force_at(1700))
    assert p.interval(env)[1] == math.inf


def test_a_partial_end_with_when_follows_the_conventions():
    p = partial_plan({"breaks": "in_force"})
    env = p.assumption("Env-indep")
    assert [e.pairs for e in p.active_partial_ends(env)] == [["close", "mates"]]
    assert p.except_pairs(env, 1600) == []


def test_partial_ends_in_the_plan_json():
    p = partial_plan()
    p.claims.append(Claim("late", A(1700, "label", "late")))
    d = p.to_dict()
    late = next(i for i in d["items"] if i["label"] == "late")
    entry = next(x for x in late["in_force"] if x["id"] == "Env-indep")
    assert entry == {"id": "Env-indep", "status": "active",
                     "except_pairs": ["mates", "full_siblings", "parent_offspring"]}
    item = next(i for i in d["items"] if i["label"] == "Env-indep")
    assert [e["pairs"] for e in item["partial_ends"]] == [["mates"], ["close", "mates"]]
    assert item["partial_ends"][0]["position"] == 1586 and item["partial_ends"][0]["when"] == {"breaks": "revokes"}
    assert item["ends"] == {"kind": "never"}
    again = Plan.from_json(p.to_json())
    assert again.to_dict() == d
    assert again.except_pairs(again.assumption("Env-indep"), 1700) == entry["except_pairs"]
    assert next(r for r in p.timeline() if r["id"] == "Env-indep")["partial_ends"][1] == {
        "pairs": ["full_siblings", "parent_offspring", "mates"], "from": 1650}


def test_partial_end_validation():
    with pytest.raises(ValueError, match="pairs only goes with"):
        End("replaced_by", id="x", pairs=["mates"])
    with pytest.raises(ValueError, match="non-empty list"):
        End("revoked_at", A(5), pairs=[])
    with pytest.raises(ValueError, match="`when` on an end"):
        End("revoked_at", A(5), when={"breaks": "revokes"})
    with pytest.raises(ValueError, match="use partial_ends"):
        Assumption("x", A(1), ends=End("revoked_at", A(5), pairs=["mates"]))
    with pytest.raises(ValueError, match="partial end is revoked_at or until"):
        Assumption("x", A(1), partial_ends=[End("revoked_at", A(5))])
    p = build()
    p.assumption("Env-indep").partial_ends = [End("revoked_at", A(100), pairs=["mates"])]   # before its start
    assert any("partial end is at 100" in e for e in p.validate())


def test_an_item_shows_the_end_that_applies_under_the_conventions():
    d = full_plan({"breaks": "revokes"}).to_dict()
    env = next(i for i in d["items"] if i["label"] == "Env-indep")
    assert env["ends"]["kind"] == "revoked_at" and env["ends"]["position"] == 1586
