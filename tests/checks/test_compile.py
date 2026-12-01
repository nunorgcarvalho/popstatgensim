"""The sync report and the plan compiler (design sections 5.3 to 5.7) on a small synthetic
document and translation (fixtures/synthetic/). Nothing here needs the user's document; the run
on the real one is in test_psgw_document.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from popstatgensim.checks.core import expr as ex
from popstatgensim.checks.core.compile import (CompileError, Translation, bind_tree, compile_plan,
                                               expand_templates, sync)
from popstatgensim.checks.core.plan import Plan
from popstatgensim.checks.core.texdoc import Finding, TexDoc

pytest.importorskip("yaml")
from popstatgensim.checks.translation import evaluators, load_translation  # noqa: E402

SYN = Path(__file__).parent / "fixtures" / "synthetic"
TRANSLATION = SYN / "translation"
TEX_TEXT = (SYN / "synthetic.tex").read_text()
BASE_T = load_translation(TRANSLATION)
EVAL = evaluators()
REVOKE = "We now explicitly revoke the \\assumptionid{Random-mating} assumption."


def translation() -> Translation:
    return copy.deepcopy(BASE_T)


def tex(old: str | None = None, new: str = "") -> TexDoc:
    """The document, with one edit (the edited text must occur exactly once)."""
    text = TEX_TEXT
    if old is not None:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return TexDoc.from_text(text)


def entry(t: Translation, box: str) -> dict:
    return next(a for a in t.assumptions if a.get("box") == box or a.get("implicit") == box)


def claim(t: Translation, ident: str) -> dict:
    return next(c for c in t.claims if c.get("id") == ident or c.get("label") == ident)


def items(d: dict) -> dict:
    return {i["label"]: i for i in d["items"]}


@pytest.fixture(scope="module")
def plan_dict():
    return compile_plan(translation(), tex(), commit="abc123", **EVAL)


# -- the synthetic run -----------------------------------------------------------------------------

def test_the_fixture_translation_is_in_sync_with_the_document():
    report = sync(translation(), tex())
    assert report.findings == [] and report.ok(strict=True)
    c = report.coverage
    assert c["boxes"] == 6 and c["boxes_translated"] == 6 and c["boxes_untranslated"] == 0
    assert c["displays"] == 6 and c["displays_unclassified"] == 0
    assert (c["displays_claims"], c["displays_definitions"], c["displays_skipped"],
            c["displays_in_boxes"]) == (3, 1, 1, 1)               # eq:draft is in a do-not-edit block


def test_items_come_out_in_document_order(plan_dict):
    labels = [i["label"] for i in plan_dict["items"]]
    assert [x for x in labels if x[0].isupper()] == ["Additive", "GE-within", "Env-indep", "Effects-indep",
                                                     "Large-N", "Two-variants", "Random-mating"]
    assert labels.index("eq:g") < labels.index("eq:vy") < labels.index("var-x") < labels.index("fig:ped")
    assert labels.index("eq:centered") < labels.index("Two-variants") < labels.index("eq:vy-am")
    pos = [i["position"] for i in plan_dict["items"]]
    assert pos == sorted(pos)
    assert plan_dict["document"]["commit"] == "abc123"
    assert plan_dict["document"]["digest"] == TexDoc.from_text(TEX_TEXT).digest


def test_the_in_force_timeline_follows_the_text(plan_dict):
    plan = Plan.from_dict(plan_dict)
    doc = TexDoc.from_text(TEX_TEXT)

    def at(quote):
        return doc.locate({"quote": quote}).pos

    base = {"Additive", "GE-within", "Env-indep", "Effects-indep", "Large-N"}
    ids = lambda pos: {a.id for a in plan.in_force_at(pos)}                      # noqa: E731
    assert ids(at("Under \\assumptionid{Additive}")) == base
    assert ids(at("For clarity, we temporarily")) == base                     # starts at the sentence
    assert ids(at("\\begin{figure}")) == base | {"Two-variants"}
    assert ids(at("We now generalize")) == base                                 # ends at this sentence
    assert ids(at("Mates are paired at random.")) == base | {"Random-mating"}
    assert ids(at("Mates' environments")) == base - {"Effects-indep"}         # revoked with Random-mating
    assert "Two-variants" not in ids(at("The phenotypic variance is nevertheless"))
    # the temporary assumption and the revoked ones are intervals of the located order
    lo, hi = plan.interval(plan.assumption("Two-variants"))
    assert lo == at("For clarity, we temporarily") and hi == at("We now generalize")


def test_plan_json_is_strict_and_round_trips(plan_dict):
    d = json.loads(json.dumps(plan_dict, allow_nan=False))
    plain = [i for i in d["items"] if i["kind"] != "definition"]
    for i in plain:                      # the compiler adds position-dependent verdicts to claims
        for e in i["in_force"]:
            e.pop("structural", None)
    again = Plan.from_dict(d).to_dict()
    assert again["items"] == plain and again["scenarios"] == d["scenarios"]
    assert again["symbols"] == d["symbols"]
    assert compile_plan(translation(), tex(), commit="abc123", **EVAL) == plan_dict     # deterministic


def test_document_block_definitions_and_notes(plan_dict):
    doc = plan_dict["document"]
    assert doc["sync"] == {"errors": 0, "warnings": 0, "notes": 0}
    assert doc["coverage"]["boxes_translated"] == 6
    assert "random mating between the sexes" in doc["notes"]["Random-mating"]
    (d,) = [i for i in plan_dict["items"] if i["kind"] == "definition"]
    assert d["label"] == "eq:centered" and d["in_force"] == [] and d["section"] == "1.2 Variance"


def test_claims_are_trees_and_sums_over_sites_have_null_bounds(plan_dict):
    by = items(plan_dict)
    for i in plan_dict["items"]:
        if i["kind"] == "claim" and i["status"] == "active" and i["claim_kind"] == "quantitative":
            ex.from_json(i["lhs"]), ex.from_json(i["rhs"])
    rhs = by["eq:g"]["rhs"]
    assert rhs["type"] == "sum" and rhs["over"] == "site" and rhs["lower"] is None and rhs["upper"] is None
    assert by["var-x"]["lhs"]["type"] == "stat"                                 # the escape hatch
    assert by["variance-qualitative"]["claim_kind"] == "qualitative"
    assert by["fig:ped"]["status"] == "skip" and by["fig:ped"]["lhs"] is None


def test_symbols_carry_bindings_and_size_of(plan_dict):
    syms = {s["id"]: s for s in plan_dict["symbols"]}
    assert syms["M"]["size_of"] == "site"
    assert syms["V_A"]["bindings"] == {"psgs": "var(g)"} and syms["V_A"]["on"] == {"generation": "t"}
    assert syms["beta"]["bindings"]["pathmgr"] == {"symbol": "beta_k"}


def test_default_tolerances_are_the_approved_ones(plan_dict):
    assert plan_dict["tolerance"] == {"z": 3, "exact": {"rel": 0.02}, "approx": {"rel": 0.05},
                                      "zero": {"abs": 0.01}}
    t = translation()
    t.document["tolerance"] = {"z": 2}
    assert compile_plan(t, tex(), **EVAL)["tolerance"]["z"] == 2


# -- structural verdicts -----------------------------------------------------------------------------

def test_every_assumption_has_a_verdict_for_every_scenario(plan_dict):
    scenarios = set(plan_dict["scenarios"])
    for i in plan_dict["items"]:
        if i["kind"] == "assumption":
            assert set(i["structural"]) == scenarios, i["label"]


def test_structural_verdicts_by_scenario_kind(plan_dict):
    by = {k: v["structural"] for k, v in items(plan_dict).items() if v["kind"] == "assumption"}
    assert by["Random-mating"]["rm"]["verdict"] == "holds"
    assert by["Random-mating"]["am_from_rm"]["verdict"] == "violated"
    assert by["Random-mating"]["am_from_rm"]["because"][0]["path"].endswith("mating.assortment")
    assert by["Random-mating"]["rm_linked"]["verdict"] == "holds"
    assert by["Large-N"]["rm"]["verdict"] == "not_evaluated"                   # no structural predicate
    assert by["Random-mating"]["mates_t0"]["verdict"] == "violated"            # a predicate over a path model
    assert by["Random-mating"]["relation_motif@full_siblings"]["verdict"] == "holds"
    assert by["Additive"]["mates_t0"]["verdict"] == "assumed"
    assert by["Additive"]["fig_step_sib"]["verdict"] == "not_evaluated"        # a pedigree


def test_profiles_may_change_sizes_not_structure():
    t = translation()
    t.scenarios["rm"]["profiles"]["full"] = copy.deepcopy(t.scenarios["am_from_rm"]["profiles"]["toy"])
    with pytest.raises(CompileError, match=r"assumption [\w-]+, scenario rm: the structural verdict differs "
                                           r"between profiles .*not structure"):
        compile_plan(t, tex(), **EVAL)
    t = translation()                      # a different size and seed leave every verdict equal
    t.scenarios["rm"]["profiles"]["full"]["population"]["founders"]["n"] = 777
    compile_plan(t, tex(), **EVAL)


def test_completed_specs_are_written_for_each_profile(plan_dict):
    rm = plan_dict["scenarios"]["rm"]
    assert rm["kind"] == "simulation" and rm["replicates"] == 4 and set(rm["profiles"]) == {"toy", "full"}
    assert isinstance(rm["profiles"]["toy"]["population"]["seed"]["value"], int)
    assert rm["profiles"]["toy"]["population"]["genome"]["n_sites"] == 100
    assert rm["profiles"]["full"]["population"]["genome"]["n_sites"] == 2000
    fig = plan_dict["scenarios"]["fig_step_sib"]
    assert fig["kind"] == "pedigree" and "profiles" not in fig


def test_a_missing_evaluator_is_an_error_not_a_silent_skip():
    with pytest.raises(CompileError, match="no `structural` evaluator"):
        compile_plan(translation(), tex(), complete=lambda s: s)
    with pytest.raises(CompileError, match="needs `complete`"):
        compile_plan(translation(), tex())


def test_a_predicate_that_cannot_be_evaluated_names_the_assumption_and_scenario():
    t = translation()
    entry(t, "Random-mating")["checks"]["path_model"] = {"path": "mating.no_such_field", "is_null": True}
    with pytest.raises(CompileError, match=r"assumption Random-mating, scenario mates_t0: the predicate "
                                           r"could not be evaluated: PredicateError"):
        compile_plan(t, tex(), **EVAL)


def test_compile_takes_plain_data_and_passed_in_functions():
    stub = {"complete": lambda s: {"completed": s},
            "structural": lambda p, spec: {"verdict": "holds", "because": []},
            "path_model": lambda p, spec: {"verdict": "holds", "because": []}}
    d = compile_plan(translation(), tex(), **stub)
    assert d["scenarios"]["rm"]["profiles"]["toy"] == {"completed": BASE_T.scenarios["rm"]["profiles"]["toy"]}
    assert items(d)["Large-N"]["structural"]["rm"]["verdict"] == "not_evaluated"


# -- relation templates ------------------------------------------------------------------------------

def test_a_relation_template_expands_to_one_scenario_per_relation(plan_dict):
    names = [n for n in plan_dict["scenarios"] if n.startswith("relation_motif")]
    assert names == [f"relation_motif@{r}" for r in ("full_siblings", "half_siblings", "parent_offspring")]
    assert "relation_motif" not in plan_dict["scenarios"]
    for n in names:
        assert plan_dict["scenarios"][n]["spec"]["pedigree"] == {"relation": n.split("@")[1]}
    assert items(plan_dict)["g-by-relation"]["scenarios"] == ["rm"] + names
    assert plan_dict["document"]["scenario_templates"] == {"relation_motif": names}


def test_template_errors_are_clear():
    sc = {"t": {"kind": "path_model", "spec": {"pedigree": {"relation": "$R"}}}}
    _, exp, lists, errs = expand_templates(sc, [("c", {"R": "close_family"}, ["t"])],
                                           {"close_family": ["a", "b"]})
    assert exp == {"t": ["t@a", "t@b"]} and lists == {"c": ["t@a", "t@b"]} and errs == []
    _, _, _, errs = expand_templates(sc, [("c", {}, ["t"])], {"close_family": ["a"]})
    assert "needs `for: {R: <relation set>}`" in errs[0]
    _, _, _, errs = expand_templates(sc, [("c", {"R": "nope"}, ["t"])], {"close_family": ["a"]})
    assert "not one of the relation sets" in errs[0]
    out, exp, _, _ = expand_templates(sc, [("c", {"R": "s"}, ["other"])], {"s": ["a"]})
    assert out == {} and exp == {}                                     # an unused template is dropped


def test_two_claims_with_different_sets_share_expansions():
    sc = {"t": {"kind": "path_model", "spec": {"pedigree": {"relation": "$R"}}}}
    out, exp, lists, _ = expand_templates(
        sc, [("c1", {"R": "s1"}, ["t"]), ("c2", {"R": "s2"}, ["t"])], {"s1": ["a", "b"], "s2": ["b", "c"]})
    assert exp["t"] == ["t@a", "t@b", "t@c"] and lists["c2"] == ["t@b", "t@c"]
    assert out["t@b"]["spec"]["pedigree"] == {"relation": "b"}


# -- the seven findings of the sync report -----------------------------------------------------------

def test_finding_1_a_stale_anchor_missing_or_ambiguous():
    t = translation()
    t.assumptions.append({"box": "A-box-that-is-gone"})
    claim(t, "eq:vy")["label"] = "eq:no-such-label"
    c = claim(t, "var-x")
    c["quote"] = "Mates"                                        # occurs three times
    entry(t, "Additive")["ends"] = {"revoked_at": {"quote": "words that never occur in the document"}}
    r = sync(t, tex())
    msgs = " | ".join(f.message for f in r.of_kind("stale_anchor"))
    assert len(r.of_kind("stale_anchor")) == 4 and not r.ok()
    assert "no assumption or approximation box" in msgs and "no \\label{eq:no-such-label}" in msgs
    assert "occurs 3 times" in msgs and "does not occur" in msgs
    with pytest.raises(CompileError) as e:
        compile_plan(t, tex(), **EVAL)
    assert e.value.report.of_kind("stale_anchor")


def test_finding_1_also_when_the_document_changed():
    r = sync(translation(), tex("We now explicitly revoke the", "We now revoke the"))
    assert [f.subject for f in r.of_kind("stale_anchor")] == [
        "assumption Effects-indep ends.revoked_at", "assumption Random-mating ends.revoked_at"]


def test_finding_1_near_disambiguates_a_repeated_quote():
    t = translation()
    c = claim(t, "var-x")
    c["quote"] = "Mates"
    assert sync(t, tex()).of_kind("stale_anchor")
    c["near"] = "eq:g"
    assert not sync(t, tex()).of_kind("stale_anchor")


def test_finding_2_an_untranslated_box_is_a_warning():
    t = translation()
    t.assumptions.remove(entry(t, "Large-N"))
    r = sync(t, tex())
    assert [f.subject for f in r.of_kind("untranslated_box")] == ["Large-N"]
    assert r.ok() and not r.ok(strict=True) and r.coverage["boxes_untranslated"] == 1
    # a new box in the document is found the same way
    new = "\\begin{assumption}{Brand-new}{A new box}\nSomething.\n\\related{x}\n\\end{assumption}\n"
    r = sync(translation(), tex("\\subsection{Variance}", new + "\\subsection{Variance}"))
    assert [f.subject for f in r.of_kind("untranslated_box")] == ["Brand-new"]


def test_a_todo_or_skipped_box_is_translated_but_not_counted_active():
    t = translation()
    entry(t, "Additive").update(status="todo")
    entry(t, "GE-within").update(status="skip", reason="not meaningful here")
    r = sync(t, tex())
    assert r.ok(strict=True)
    assert r.coverage["boxes_todo"] == 1 and r.coverage["boxes_skip"] == 1 and r.coverage["boxes_translated"] == 4
    d = compile_plan(t, tex(), **EVAL)
    assert all(v["verdict"] == "not_evaluated" for v in items(d)["Additive"]["structural"].values())


def test_finding_3_a_labeled_display_that_is_nothing_is_a_warning():
    t = translation()
    t.definitions.remove({"label": "eq:centered"})
    r = sync(t, tex())
    assert [f.subject for f in r.of_kind("unclassified_display")] == ["eq:centered"]
    assert r.ok() and not r.ok(strict=True)
    t.claims.append({"label": "eq:centered", "status": "skip", "reason": "a definition"})     # a skip covers it
    assert sync(t, tex()).ok(strict=True)


def test_finding_4_a_claim_whose_quoted_latex_changed():
    old, new = "&=\\; V_A^{(t)} + V_E", "&=\\; V_A^{(t)} + 2 V_E"
    r = sync(translation(), tex(old, new))
    f = r.of_kind("changed_equation")
    assert [x.subject for x in f] == ["claim eq:vy"] and not r.ok() and f[0].line is not None
    with pytest.raises(CompileError):
        compile_plan(translation(), tex(old, new), **EVAL)


def test_finding_4_does_not_fire_for_spacing_or_sizing_edits():
    r = sync(translation(), tex("\\beta_k\\, x_{ik}", "\\beta_k \\;\\, x_{ik}"))
    assert not r.of_kind("changed_equation")
    r = sync(translation(), tex("\\beta_k\\, x_{ik}", "\\beta_k x_{ik} \\quad"))
    assert not r.of_kind("changed_equation")


def test_finding_5_a_symbol_the_table_does_not_have():
    t = translation()
    t.symbols = [s for s in t.symbols if s["id"] != "V_E"]
    r = sync(t, tex())
    f = r.of_kind("unknown_symbol")
    assert {x.subject for x in f} == {"claim eq:vy", "claim eq:vy-am"} and not r.ok()
    assert "not in the symbol table" in f[0].message


def test_finding_6_an_assumption_cited_just_before_a_claim_but_not_in_rests_on():
    t = translation()
    claim(t, "eq:g")["rests_on"] = ["Additive"]
    r = sync(t, tex())
    f = r.of_kind("missing_rests_on")
    assert [(x.subject, x.message.split()[0]) for x in f] == [("eq:g", "GE-within")]
    assert f[0].severity == "note" and r.ok(strict=True)


def test_finding_7_an_entry_inside_a_do_not_edit_block_is_not_in_force():
    t = translation()
    t.assumptions.append({"implicit": "M-draft", "quote": "All populations require a mating model.",
                          "statement": "draft"})
    t.claims.append({"id": "draft-claim", "label": "eq:draft", "lhs": {"expr": "1"}, "rhs": {"expr": "1"}})
    r = sync(t, tex())
    assert {f.subject for f in r.of_kind("do_not_edit")} == {"M-draft", "draft-claim"}
    assert r.ok(strict=True) and r.coverage["displays"] == 6              # eq:draft is not counted
    by = items(compile_plan(t, tex(), **EVAL))
    assert by["M-draft"]["excluded"] is True
    assert "M-draft" not in {x["id"] for x in by["eq:vy-am"]["in_force"]}
    assert by["draft-claim"]["status"] == "skip" and "do-not-edit" in by["draft-claim"]["reason"]


def test_each_finding_has_its_own_kind_and_the_failing_ones_fail():
    expected = {"stale_anchor": "error", "changed_equation": "error", "unknown_symbol": "error",
                "unparsable_equation": "error", "bad_entry": "error", "untranslated_box": "warning",
                "unclassified_display": "warning", "missing_rests_on": "note", "do_not_edit": "note"}
    for kind, sev in expected.items():
        assert Finding(kind, "x", "m").severity == sev, kind


def test_findings_are_listed_in_document_order_within_a_kind():
    t = translation()
    t.definitions.remove({"label": "eq:centered"})
    t.claims.append({"label": "eq:draft", "status": "skip"})        # (inside do-not-edit: not counted)
    t.assumptions.remove(entry(t, "Large-N"))
    t.assumptions.remove(entry(t, "Additive"))
    r = sync(t, tex())
    boxes = [f.subject for f in r.of_kind("untranslated_box")]
    assert boxes == ["Additive", "Large-N"] and [f.kind for f in r.findings][0] == "untranslated_box"


# -- binding rules -----------------------------------------------------------------------------------

SLOTS = {"beta": {"k": "site"}, "D": {"k": "site", "l": "site", "t": "generation"},
         "V_A": {"t": "generation"}, "x": {"i": "individual", "k": "site"}, "p": {"k": "site"}}
LIT = {"m", "p", "o"}


def sym(name, **idx):
    return ex.Sym(name, tuple(idx.items()))


def bind(tree, free=None, slots=SLOTS):
    return bind_tree(tree, free or {}, LIT, slots)


def test_a_letter_that_is_neither_bound_nor_in_for_is_an_error():
    _, errs = bind(sym("beta", k="k"))
    assert "neither bound by a sum nor a key of `for`" in errs[0]
    _, errs = bind(sym("beta", k="k"), {"k": "site"})
    assert errs == []
    _, errs = bind(sym("V_A", t="t"), {"k": "site"})
    assert errs and "'t'" in errs[0]


def test_literals_digits_roles_and_multiletter_words_are_not_letters():
    for value in ("0", "m", "eq", "mother", "12"):
        _, errs = bind(sym("V_A", t=value))
        assert errs == [], value
    _, errs = bind(sym("x", i="m(i)", k="k"), {"i": "individual", "k": "site"})
    assert errs == []
    _, errs = bind(sym("x", i="m(j)", k="k"), {"i": "individual", "k": "site"})
    assert errs and "'j'" in errs[0]


def test_a_sum_binds_its_letter_and_over_is_filled_from_the_slot():
    out, errs = bind(ex.Sum("l", sym("beta", k="l")))
    assert errs == [] and out.over == "site"
    out, errs = bind(ex.Sum("s", sym("V_A", t="s")))
    assert errs == [] and out.over == "generation"
    _, errs = bind(ex.Sum("l", sym("beta", k="l"), over="generation"))
    assert any("declared a generation sum" in e for e in errs)
    _, errs = bind(ex.Sum("l", ex.Num(1)))
    assert any("cannot be determined" in e for e in errs)


def test_no_shadowing_and_a_sum_index_is_never_a_key_of_for():
    inner = ex.Sum("k", ex.Op("mul", (sym("beta", k="k"), sym("p", k="k"))))
    _, errs = bind(ex.Sum("k", ex.Op("mul", (sym("beta", k="k"), inner))))
    assert any("nested in another sum over k" in e for e in errs)
    _, errs = bind(ex.Sum("k", sym("beta", k="k")), {"k": "site"})
    assert any("also a letter of `for`" in e for e in errs)


def test_excluding_is_free_in_the_sum_with_the_same_type():
    tree = ex.Sum("l", sym("D", k="k", l="l", t="t"), excluding="k")
    out, errs = bind(tree, {"k": "site", "t": "generation"})
    assert errs == [] and out.excluding == "k"
    _, errs = bind(tree, {"t": "generation"})
    assert any("neither bound outside the sum nor a letter of `for`" in e for e in errs)
    _, errs = bind(tree, {"k": "individual", "t": "generation"})
    assert any("excludes k, a individual index" in e for e in errs)
    nested = ex.Sum("k", ex.Sum("l", ex.Op("mul", (sym("D", k="k", l="l", t="t"), sym("V_A", t="t"))),
                                excluding="k"))
    _, errs = bind(nested, {"t": "generation"})
    assert errs == []                                    # bound by the enclosing sum


def test_bounds_are_for_generation_sums_and_come_in_pairs():
    ok = ex.Sum("s", sym("V_A", t="s"), ex.Num(0), sym("t"))
    _, errs = bind(ok, {"t": "generation"})
    assert errs == []
    _, errs = bind(ex.Sum("s", sym("V_A", t="s"), ex.Num(0), None), {})
    assert any("has one bound" in e for e in errs)
    _, errs = bind(ex.Sum("k", sym("beta", k="k"), ex.Num(1), sym("M")))
    assert any("only generation sums have bounds" in e for e in errs)
    with pytest.raises(ex.ExprError, match="bounds are only allowed on generation sums"):
        ex.to_json(ex.Sum("k", sym("beta", k="k"), ex.Num(1), sym("M"), over="site"))


def test_only_a_generation_offset_may_touch_a_summed_index():
    _, errs = bind(ex.Sum("s", sym("V_A", t="s+1")))
    assert errs == []
    _, errs = bind(ex.Sum("s", sym("V_A", t="2*s")))
    assert any("only a generation offset" in e for e in errs)
    _, errs = bind(ex.Sum("k", sym("x", i="k", k="k")))
    assert any("site index but fills the individual slot" in e or "different types" in e for e in errs)


def test_binding_errors_reach_the_sync_report_with_the_claim_named():
    t = translation()
    claim(t, "eq:g")["for"] = {}
    msgs = [f.message for f in sync(t, tex()).of_kind("unparsable_equation")]
    assert any("neither bound by a sum nor a key of `for`" in m and "'i'" in m for m in msgs)
    t = translation()
    claim(t, "eq:vy")["for"] = {"t": "individuals"}
    assert any("individual index but fills the generation slot" in f.message for f in sync(t, tex()).errors)


def test_for_letters_and_relation_sets_are_checked():
    t = translation()
    claim(t, "eq:g")["for"] = {"i": "no_such_set"}
    assert any("not an index set" in f.message for f in sync(t, tex()).of_kind("bad_entry"))


# -- malformed entries -------------------------------------------------------------------------------

def test_malformed_entries_are_bad_entry_findings():
    t = translation()
    t.assumptions[0]["typo_key"] = 1
    t.assumptions[1]["expect"] = {"rm": "maybe"}
    t.claims[0]["relation"] = "<="
    t.claims[1]["methods"] = ["divination"]
    t.claims.append(dict(t.claims[2]))
    t.symbols[0]["pathmgr_binding"] = "x"
    msgs = " | ".join(f.message for f in sync(t, tex()).of_kind("bad_entry"))
    for part in ("unknown key(s) ['typo_key']", "expect[rm]", "relation '<='", "unknown method", "listed twice",
                 "unknown key(s) ['pathmgr_binding']"):
        assert part in msgs, part


def test_references_to_unknown_ids_and_scenarios_stop_the_compile():
    t = translation()
    entry(t, "Large-N")["justifies"] = ["Nope"]
    claim(t, "eq:vy")["scenarios"] = ["no_such_scenario"]
    with pytest.raises(CompileError) as e:
        compile_plan(t, tex(), **EVAL)
    assert "justifies unknown assumption 'Nope'" in str(e.value)
    assert "unknown scenario 'no_such_scenario'" in str(e.value)


def test_a_simulation_scenario_needs_both_profiles_and_a_valid_sheet():
    t = translation()
    del t.scenarios["rm"]["profiles"]["full"]
    with pytest.raises(CompileError, match="toy and a full profile"):
        compile_plan(t, tex(), **EVAL)
    t = translation()
    t.scenarios["rm"]["profiles"]["toy"]["population"]["genome"] = {"kind": "no_such_genome"}
    with pytest.raises(CompileError, match="profile toy: complete failed"):
        compile_plan(t, tex(), **EVAL)
    t = translation()
    t.scenarios["bad@name"] = copy.deepcopy(t.scenarios["rm"])
    with pytest.raises(CompileError, match="reserved"):
        compile_plan(t, tex(), **EVAL)


def test_a_box_entry_cannot_change_the_kind_the_document_gives():
    t = translation()
    entry(t, "Large-N")["kind"] = "assumption"
    assert any("disagrees with the document" in f.message for f in sync(t, tex()).of_kind("bad_entry"))


# -- the translation as data -------------------------------------------------------------------------

def test_the_yaml_layer_reads_on_as_a_key_not_a_boolean():
    sheet = BASE_T.scenarios["am_from_rm"]["profiles"]["toy"]["population"]["schedule"][1]
    assert sheet["mating"]["assortment"] == {"on": "y", "r": 0.4}
    assert BASE_T.literals == {"origin": ["m", "p"], "individual": ["m", "p", "o"]}
    assert any(s["id"] == "M" and s.get("size_of") == "site" for s in BASE_T.symbols)
    assert next(s for s in BASE_T.symbols if s["id"] == "V_A")["on"] == {"generation": "t"}


def test_translation_accepts_a_bare_symbol_list_with_a_literals_entry():
    t = Translation.from_dict({"symbols": [{"tex": "x", "id": "x"}, {"literals": {"origin": ["m"]}}]})
    assert t.literals == {"origin": ["m"]} and len(t.symbols) == 1
    with pytest.raises(CompileError, match="unknown translation section"):
        Translation.from_dict({"clams": []})


def test_an_expr_side_in_a_derived_check_is_parsed_to_a_tree(plan_dict):
    lhs = items(plan_dict)["Large-N"]["checks"]["derived"][0]["lhs"]
    assert lhs["type"] == "stat" and ex.to_text(ex.from_json(lhs)).startswith("mean(")
    bad = translation()
    entry(bad, "Large-N")["checks"]["derived"][0]["lhs"] = {"expr": "mean(("}
    assert any("checks.derived[0].lhs" in f.message for f in sync(bad, tex()).of_kind("bad_entry"))


# -- the command line --------------------------------------------------------------------------------

def test_check_sync_and_compile_on_the_command_line(tmp_path, capsys):
    from popstatgensim.cli import main

    assert main(["check", "sync", str(TRANSLATION), "--strict"]) == 0
    assert capsys.readouterr().out.strip().startswith("coverage:")
    out = tmp_path / "plan.json"
    assert main(["check", "compile", str(TRANSLATION), "-o", str(out), "--commit", "abc123"]) == 0
    d = json.loads(out.read_text())
    assert d["schema"] == "psgs.plan/1" and d["document"]["commit"] == "abc123"
    # a working copy that changed an equation: sync fails (exit 1) and says which claim
    edited = tmp_path / "edited.tex"
    edited.write_text(TEX_TEXT.replace("&=\\; V_A^{(t)} + V_E", "&=\\; V_A^{(t)} + 2 V_E"))
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited)]) == 1
    text = capsys.readouterr().out
    assert "changed_equation" in text and "eq:vy" in text
    assert main(["check", "compile", str(TRANSLATION), "--tex", str(edited)]) == 1
    assert "the translation has errors" in capsys.readouterr().err
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_coverage_warnings_fail_only_with_strict(tmp_path, capsys):
    from popstatgensim.cli import main

    edited = tmp_path / "more.tex"
    new = "\\begin{assumption}{Brand-new}{A new box}\nSomething.\n\\related{x}\n\\end{assumption}\n"
    edited.write_text(TEX_TEXT.replace("\\subsection{Variance}", new + "\\subsection{Variance}"))
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited)]) == 0
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited), "--strict"]) == 1
    assert "untranslated_box" in capsys.readouterr().out


# -- the rulings: partial revocation, clauses, defaults ------------------------------------------------

def test_breaks_is_a_partial_revocation_for_mates(plan_dict):
    by = items(plan_dict)
    assert plan_dict["conventions"]["breaks"] == "revokes"
    env = by["Env-indep"]
    assert env["ends"] == {"kind": "never"}                              # still in force for other pairs
    (pe,) = env["partial_ends"]
    assert pe["kind"] == "revoked_at" and pe["pairs"] == ["mates"] and pe["when"] == {"breaks": "revokes"}
    assert pe["anchor"]["kind"] == "quote" and isinstance(pe["position"], int)
    before = {e["id"]: e["except_pairs"] for e in by["eq:vy"]["in_force"]}
    after = {e["id"]: e["except_pairs"] for e in by["eq:vy-am"]["in_force"]}
    assert before["Env-indep"] == [] and after["Env-indep"] == ["mates"] and after["Additive"] == []
    # Random-mating is revoked outright, and so is the entry whose text says "no assortative mating"
    assert by["Random-mating"]["ends"]["kind"] == "revoked_at" and "pairs" not in by["Random-mating"]["ends"]
    eg = by["Effects-indep"]
    assert eg["ends"]["position"] == by["Random-mating"]["ends"]["position"]
    assert "until the text says" in eg["provisional"] and by["Large-N"]["provisional"] is None
    assert "Effects-indep" not in {e["id"] for e in by["eq:vy-am"]["in_force"]}


def test_breaks_in_force_drops_the_partial_ends():
    t = translation()
    t.document["conventions"]["breaks"] = "in_force"
    by = items(compile_plan(t, tex(), **EVAL))
    assert by["Env-indep"]["partial_ends"] == []
    assert all(e["except_pairs"] == [] for e in by["eq:vy-am"]["in_force"])


def test_a_justified_approximation_is_not_in_conflict(plan_dict):
    by = items(plan_dict)
    assert by["Random-mating"]["justifies"] == ["Large-N"] and by["Large-N"]["ends"] == {"kind": "never"}


def test_structural_clauses_are_dropped_where_their_pairs_are_revoked(plan_dict):
    by = items(plan_dict)
    full = by["Env-indep"]["structural"]["am_from_rm"]               # over the full domain
    assert full["verdict"] == "violated" and full["because"][0]["pairs"] == ["mates"]
    assert by["Env-indep"]["structural"]["rm"]["verdict"] == "holds"
    after = next(e for e in by["eq:vy-am"]["in_force"] if e["id"] == "Env-indep")
    assert after["structural"] == {"am_from_rm": {"verdict": "holds", "because": []}}
    before = next(e for e in by["eq:vy"]["in_force"] if e["id"] == "Env-indep")
    assert before["structural"]["am_from_rm"] == full                # nothing dropped yet
    # a bare predicate is one clause over all pairs and keeps its verdict at every position
    add = next(e for e in by["eq:vy-am"]["in_force"] if e["id"] == "Additive")
    assert add["structural"]["am_from_rm"] == by["Additive"]["structural"]["am_from_rm"]
    assert "structural" not in by["Env-indep"]["in_force"][0]        # assumption items carry none
    assert set(after["structural"]) == set(by["eq:vy-am"]["scenarios"])


def test_a_clause_list_is_normalized_and_checked():
    from popstatgensim.checks.core.compile import _clauses

    p = {"path": "a", "equals": 1}
    assert _clauses(None) == [] and _clauses(p) == [("all", p)]
    assert _clauses({"pairs": ["mates"], "predicate": p}) == [(["mates"], p)]
    assert _clauses([{"predicate": p}, {"pairs": "all", "predicate": p}]) == [("all", p), ("all", p)]
    for bad in ([{"pairs": ["a"]}], [{"predicate": p, "extra": 1}], [{"pairs": [], "predicate": p}],
                [{"pairs": "mates", "predicate": p}]):
        with pytest.raises(ValueError):
            _clauses(bad)
    t = translation()
    entry(t, "Env-indep")["checks"]["structural"] = [{"pairs": ["mates"]}]
    assert any("checks.structural" in f.message for f in sync(t, tex()).of_kind("bad_entry"))


def test_a_clause_dropped_everywhere_is_not_evaluated_there():
    t = translation()
    entry(t, "Env-indep")["checks"]["structural"] = [
        {"pairs": ["mates"], "predicate": {"named": "mating.no_assortment", "args": {"phase": "all"}}}]
    by = items(compile_plan(t, tex(), **EVAL))
    v = next(e for e in by["eq:vy-am"]["in_force"] if e["id"] == "Env-indep")["structural"]["am_from_rm"]
    assert v["verdict"] == "not_evaluated" and "revoked for these pairs" in v["because"][0]["reason"]
    assert by["Env-indep"]["structural"]["am_from_rm"]["verdict"] == "violated"


def test_pairs_may_name_a_relation_set():
    t = translation()
    e = entry(t, "Env-indep")
    e["partial_ends"][0]["pairs"] = ["close_family", "mates"]
    e["checks"]["structural"][1]["pairs"] = ["close_family"]
    by = items(compile_plan(t, tex(), **EVAL))
    late = next(x for x in by["eq:vy-am"]["in_force"] if x["id"] == "Env-indep")
    assert late["except_pairs"] == ["full_siblings", "half_siblings", "parent_offspring", "mates"]
    assert late["structural"]["am_from_rm"]["verdict"] == "holds"      # the set lies inside except_pairs


def test_a_partial_end_needs_a_derived_check_indexed_by_relation_that_covers_it():
    t = translation()
    e = entry(t, "Env-indep")

    def msg():
        return " ".join(f.message for f in sync(t, tex()).of_kind("bad_entry"))

    e["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j])"}, "rhs": {"expr": "0"}}]
    assert "needs a derived check indexed by relation" in msg()
    e["checks"].pop("derived")
    assert "needs a derived check indexed by relation" in msg()
    e["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j]; pairs=close_family)"}, "rhs": {"expr": "0"}}]
    assert "no derived check covers the relations ['mates']" in msg()
    e["checks"]["derived"][0]["pairs"] = "mates"                      # a `pairs` key covers it
    assert msg() == ""
    e["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j]; pairs=mates+close_family)"}, "rhs": {"expr": "0"}}]
    assert msg() == ""
    e["checks"]["derived"] = []
    with pytest.raises(CompileError):
        compile_plan(t, tex(), **EVAL)


def test_malformed_partial_ends_are_bad_entries():
    t = translation()
    entry(t, "Env-indep")["partial_ends"] = [
        {"revoked_at": {"quote": "breaking \\assumptionid{Env-indep} for mates"}},
        {"replaced_by": "x", "pairs": ["mates"]},
        {"revoked_at": {"quote": "breaking \\assumptionid{Env-indep} for mates"}, "pairs": []},
        {"revoked_at": {"quote": "never occurs in the document"}, "pairs": ["mates"]}]
    r = sync(t, tex())
    assert len(r.of_kind("bad_entry")) >= 3 and len(r.of_kind("stale_anchor")) == 1


def test_a_partial_end_before_the_start_stops_the_compile():
    t = translation()
    e = entry(t, "Large-N")
    e["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j]; pairs=mates)"}, "rhs": {"expr": "0"}}]
    e["partial_ends"] = [{"revoked_at": {"section": "Phenotypes"}, "pairs": ["mates"]}]
    with pytest.raises(CompileError, match="partial end is at"):
        compile_plan(t, tex(), **EVAL)


# -- tolerance for predicted-zero checks ------------------------------------------------------------------

def zero_claim(lhs, **extra):
    return {"id": "zero-claim", "label": "eq:g", "lhs": {"expr": lhs}, "rhs": {"expr": "0"},
            "relation": "≈", "scenarios": ["rm"], **extra}


def zero_messages(t):
    return " | ".join(f.message for f in sync(t, tex()).of_kind("bad_entry"))


def test_zero_abs_applies_directly_only_to_a_dimensionless_left_side():
    for lhs in ("corr(g[i], e[j]; pairs=mates)", "fraction(Theta > 0; pairs=mates)"):
        t = translation()
        t.claims.append(zero_claim(lhs))
        assert "predicted-zero" not in zero_messages(t), lhs
    t = translation()
    t.claims.append(zero_claim("cov(x_m, x_p; by=site)"))
    assert "a predicted-zero check needs a dimensionless left side" in zero_messages(t)
    t.claims[-1]["tolerance"] = {"abs": 0.01}                       # an absolute band is not a scale
    assert "predicted-zero" in zero_messages(t)
    t.claims[-1]["tolerance"] = {"of": "p*q"}                      # a scale: band = zero.abs * p*q
    assert zero_messages(t) == ""
    t.claims[-1]["tolerance"] = {"of": "p*("}
    assert "tolerance.of is not an expression" in zero_messages(t)
    t = translation()
    t.claims.append(zero_claim("my_dimensionless_fit(g, e)"))
    assert "predicted-zero" in zero_messages(t)
    assert "predicted-zero" not in " | ".join(
        f.message for f in sync(t, tex(), dimensionless={"my_dimensionless_fit"}).of_kind("bad_entry"))
    with pytest.raises(CompileError, match="predicted-zero"):
        compile_plan(translation_with(zero_claim("var(g)")), tex(), **EVAL)


def test_tolerance_of_alone_is_written_with_the_policy_zero_width():
    def of_alone(t):
        d = compile_plan(t, tex(), **EVAL)
        row = items(d)
        return row["zero-claim"]["tolerance"], row["Large-N"]["checks"]["derived"][0]["tolerance"]

    t = translation()
    t.claims.append(zero_claim("cov(x_m, x_p; by=site)", tolerance={"of": "p*q"}))
    entry(t, "Large-N")["checks"]["derived"][0]["tolerance"] = {"of": "p*q"}
    assert of_alone(t) == ({"of": "p*q", "rel": 0.01},) * 2
    t.document["tolerance"] = {"zero": {"abs": 0.03}}
    assert of_alone(t) == ({"of": "p*q", "rel": 0.03},) * 2


def test_abs_with_of_is_a_compile_error():
    t = translation()
    t.claims.append(zero_claim("cov(x_m, x_p; by=site)", tolerance={"abs": 0.02, "of": "p*q"}))
    assert "write {rel: 0.02, of: p*q}" in zero_messages(t)
    with pytest.raises(CompileError, match=r"write \{rel: 0.02, of: p\*q\}"):
        compile_plan(t, tex(), **EVAL)


def test_of_alone_on_a_non_zero_check_is_refused_and_rel_of_is_kept():
    t = translation()
    c = zero_claim("var(g)", tolerance={"of": "p*q"})
    c["rhs"] = {"expr": "1"}
    t.claims.append(c)
    assert "allowed only on a predicted-zero check" in zero_messages(t)
    c["tolerance"] = {"rel": 0.02, "of": "p*q"}
    assert zero_messages(t) == ""


def translation_with(c):
    t = translation()
    t.claims.append(c)
    return t


def test_a_non_zero_prediction_needs_no_scale():
    t = translation()
    c = zero_claim("var(g)")
    c["rhs"] = {"expr": "1"}
    t.claims.append(c)
    assert zero_messages(t) == ""


def test_a_predicted_zero_derived_check_needs_a_scale_too():
    t = translation()
    entry(t, "Large-N")["checks"]["derived"][0].pop("tolerance")
    assert "checks.derived[0]: a predicted-zero check needs" in zero_messages(t)
    entry(t, "Large-N")["checks"]["derived"][0]["tolerance"] = {"rel": 0.01, "of": "p*q"}
    assert zero_messages(t) == ""
    # the synthetic fixture's other predicted-zero checks are correlations: dimensionless
    assert next(a for a in BASE_T.assumptions if a.get("box") == "Env-indep")["checks"]["derived"][0]["rhs"] == {"expr": "0"}


# -- generation_origin ---------------------------------------------------------------------------------

def test_generation_origin_defaults_to_generation_zero_and_is_carried(plan_dict):
    assert plan_dict["scenarios"]["rm"]["generation_origin"] == {"generation": 0}
    t = translation()
    t.scenarios["am_from_rm"]["generation_origin"] = {"phase": 1}
    t.scenarios["rm"]["generation_origin"] = {"generation": 2}
    d = compile_plan(t, tex(), **EVAL)
    assert d["scenarios"]["am_from_rm"]["generation_origin"] == {"phase": 1}
    assert d["scenarios"]["rm"]["generation_origin"] == {"generation": 2}
    assert Plan.from_dict(d).to_dict()["scenarios"] == d["scenarios"]
    assert "generation_origin" not in d["scenarios"]["fig_step_sib"]          # only sized scenarios have one


def test_generation_origin_is_checked():
    for bad in ({"phase": 1, "generation": 0}, {"phase": -1}, {"generation": 1.5}, {"stage": 1}, {}, "t0"):
        t = translation()
        t.scenarios["rm"]["generation_origin"] = bad
        with pytest.raises(CompileError, match="generation_origin"):
            compile_plan(t, tex(), **EVAL)
    t = translation()
    t.scenarios["rm"]["generation_origin"] = {"phase": 3}                  # the schedule has one phase
    assert any("not a phase" in f.message for f in sync_with_scenarios(t))
    t = translation()
    t.scenarios["fig_step_sib"]["generation_origin"] = {"generation": 0}
    with pytest.raises(CompileError, match="takes no profiles, replicates, generation_origin or equilibrium|must not have"):
        compile_plan(t, tex(), **EVAL)


def sync_with_scenarios(t):
    try:
        compile_plan(t, tex(), **EVAL)
    except CompileError as e:
        return e.report.of_kind("bad_entry")
    return []


# -- conditional claims ------------------------------------------------------------------------------------

COV_DISPLAY = ("\\begin{equation}\\label{eq:cov-grm}\n  \\E[y_i y_j \\mid A_{ij}] \\;\\approx\\; V_A A_{ij}\n"
               "\\end{equation}\n")


def conditional(rhs, **extra):
    t = translation()
    t.symbols += [{"tex": "A_{ij}", "id": "A", "indices": {"i": "individual", "j": "individual"}},
                  {"tex": "V_A", "id": "V_A"}]
    t.claims.append({"id": "cov-grm", "label": "eq:cov-grm", "lhs": "\\E[y_i y_j \\mid A_{ij}]", "rhs": rhs,
                     "relation": "≈", "for": {"(i, j)": "all_pairs"}, "scenarios": ["rm"], **extra})
    return t


def cond_tex(rhs_tex="V_A A_{ij}"):
    return tex("We define the centered phenotype:",
               COV_DISPLAY.replace("V_A A_{ij}", rhs_tex) + "We define the centered phenotype:")


def test_the_compile_step_stores_no_regressor_or_scale_of_its_own():
    """Design 5.8, one implementation: the engine's lowering decides regressor and scale; compile
    writes neither (the lhs keeps its given)."""
    for rhs in ("V_A A_{ij}", "V_A", "V_A (g_i + e_i)", "V_A g_i g_j"):
        c = items(compile_plan(conditional(rhs), cond_tex(rhs), **EVAL))["cov-grm"]
        assert "regressor" not in c["options"] and "scale" not in c["options"]
        assert c["lhs"]["type"] == "stat" and c["lhs"]["stat"] == "mean" and len(c["lhs"]["given"]) == 1


def test_an_entrys_own_regressor_is_parsed_bound_and_kept():
    t = conditional("V_A g_i g_j")
    t.claims[-1]["regressor"] = "g_i g_j"
    d = compile_plan(t, cond_tex("V_A g_i g_j"), **EVAL)
    assert items(d)["cov-grm"]["options"]["regressor"]["op"] == "mul"
    t.claims[-1]["regressor"] = {"expr": "g[i] * g[j]"}
    assert not sync(t, cond_tex("V_A g_i g_j")).of_kind("bad_entry")
    t.claims[-1]["regressor"] = "g_i g_k"                                      # an unbound letter
    assert sync(t, cond_tex("V_A g_i g_j")).of_kind("unparsable_equation")


def bound(t: Translation) -> Translation:
    """The conditional claim's symbols bound for psgs (y, the pedigree kinship pi_hat, var(g))."""
    for e in t.symbols:
        if e["id"] in ("y", "g", "e"):
            e["psgs"] = e["id"]
        elif e["id"] == "A":
            e["psgs"] = "pi_hat"
        elif e["id"] == "V_A" and "indices" not in e:
            e["psgs"] = "var(g)"
    return t


def test_the_compile_step_validates_a_claim_with_the_engines_lowering():
    """A claim the lowering refuses with `error` is an `unlowerable_claim` (the same message the
    engine would report); compile without the lowering passed in does not look."""
    t = bound(conditional("V_A A_{ij}"))
    t.claims[-1]["for"] = {"(i, j)": "full_siblings"}       # pedigree kinship constant in one relation
    t.claims[-1]["methods"] = ["simulation"]
    with pytest.raises(CompileError) as e:
        compile_plan(t, cond_tex(), **EVAL)
    (f,) = e.value.report.of_kind("unlowerable_claim")
    assert f.severity == "error" and f.subject == "claim cov-grm" and "constant over" in f.message
    plain = {k: v for k, v in EVAL.items() if k != "lower"}
    compile_plan(t, cond_tex(), **plain)
    t.claims[-1]["for"] = {"(i, j)": "close_family"}        # pooled over a relation set: lowered
    compile_plan(bound(t), cond_tex(), **EVAL)


# -- symbol keys: kind, ref, status, define; assumption decided_by ----------------------------------

def _with_symbols(t: Translation, *extra: dict) -> Translation:
    t.symbols = [*t.symbols, *extra]
    return t


def test_kind_and_ref_are_documentary_and_copied_into_the_plan():
    t = translation()
    next(s for s in t.symbols if s["id"] == "V_E").update(kind="variance component", ref=["S4", "S9"])
    d = compile_plan(t, tex(), **EVAL)
    sym = next(s for s in d["symbols"] if s["id"] == "V_E")
    assert sym["kind"] == "variance component" and sym["ref"] == ["S4", "S9"]
    bad = translation()
    next(s for s in bad.symbols if s["id"] == "V_E").update(ref="S4")
    assert any("`ref` is a list" in f.message for f in sync(bad, tex()).errors)


def test_a_todo_symbol_needs_a_reason_and_is_counted_in_coverage():
    t = translation()
    next(s for s in t.symbols if s["id"] == "V_E").update(status="todo")
    assert any("needs a `reason`" in f.message for f in sync(t, tex()).errors)
    next(s for s in t.symbols if s["id"] == "V_E").update(reason="no quantity yet")
    r = sync(t, tex())
    assert r.ok() and r.coverage["symbols_todo"] == 1 and r.coverage["symbols_todo_ids"] == ["V_E"]
    d = compile_plan(t, tex(), **EVAL)
    sym = next(s for s in d["symbols"] if s["id"] == "V_E")
    assert sym["status"] == "todo" and sym["reason"] == "no quantity yet"
    assert d["document"]["coverage"]["symbols_todo"] == 1
    other = next(s for s in compile_plan(translation(), tex(), **EVAL)["symbols"] if s["id"] == "V_E")
    assert "status" not in other
    with pytest.raises(CompileError):
        t2 = translation()
        next(s for s in t2.symbols if s["id"] == "V_E").update(status="maybe")
        compile_plan(t2, tex(), **EVAL)


def _h_symbol(**kw) -> dict:
    return {"tex": 'H^{(t)}', "id": "H", "indices": {"t": "generation"}, **kw}


def _h_tex() -> TexDoc:
    return tex("\\label{eq:vy}\n\\begin{aligned}\n  V_Y^{(t)} \\;&=\\; V_A^{(t)} + V_E",
               "\\label{eq:vy}\n\\begin{aligned}\n  H^{(t+1)} \\;&=\\; \\frac{V_A^{(t+1)}}{V_Y^{(t+1)}}")


def test_define_with_the_documents_latex_substitutes_the_tree_with_index_bindings():
    t = _with_symbols(translation(), _h_symbol(define=r'\frac{V_A^{(t)}}{V_Y^{(t)}}'))
    c = claim(t, "eq:vy")
    c["lhs"], c["rhs"] = r'H^{(t+1)}', r'\frac{V_A^{(t+1)}}{V_Y^{(t+1)}}'
    d = compile_plan(t, _h_tex(), **EVAL)
    lhs = items(d)["eq:vy"]["lhs"]
    assert lhs["type"] == "op" and lhs["op"] == "div"
    assert [(a["name"], a["indices"]) for a in lhs["args"]] == [("V_A", {"t": "t+1"}), ("V_Y", {"t": "t+1"})]
    assert not any(s["id"] == "H" and s["bindings"] for s in d["symbols"])
    assert next(s for s in d["symbols"] if s["id"] == "H")["define"]
    assert "H" not in json.dumps({k: v for k, v in items(d)["eq:vy"].items() if k in ("lhs", "rhs")})


def test_define_with_an_expr_over_symbol_ids_and_chains():
    t = _with_symbols(translation(),
                      {"tex": 'R', "id": "R", "define": {"expr": "V_E / V_Y"}},
                      {"tex": 'S', "id": "S", "define": {"expr": "R + 1"}})
    claim(t, "eq:vy")["rhs"] = {"expr": "S"}
    d = compile_plan(t, tex(), **EVAL)
    assert ex.to_text(ex.from_json(items(d)["eq:vy"]["rhs"])) == "V_E/V_Y + 1"


def test_define_of_an_unknown_id_is_an_error():
    t = _with_symbols(translation(), {"tex": 'R', "id": "R", "define": {"expr": "V_E / nothing"}})
    assert any("unknown symbol id(s) ['nothing']" in f.message for f in sync(t, tex()).errors)


def test_a_cycle_of_definitions_is_a_compile_error_naming_it():
    t = _with_symbols(translation(),
                      {"tex": 'R', "id": "R", "define": {"expr": "S * 2"}},
                      {"tex": 'S', "id": "S", "define": {"expr": "R + 1"}})
    with pytest.raises(CompileError) as e:
        compile_plan(t, tex(), **EVAL)
    assert "the definitions of symbols form a cycle: R -> S -> R" in str(e.value)
    t = _with_symbols(translation(), {"tex": 'R', "id": "R", "define": {"expr": "R"}})
    with pytest.raises(CompileError, match="cycle: R -> R"):
        compile_plan(t, tex(), **EVAL)


def test_a_symbol_has_bindings_or_define_not_both():
    t = _with_symbols(translation(), {"tex": 'R', "id": "R", "psgs": "var(g)", "define": {"expr": "V_E"}})
    f = [x.message for x in sync(t, tex()).errors]
    assert any("bindings or `define`, not both" in m for m in f)


def test_define_is_substituted_in_derived_checks_of_assumptions():
    t = _with_symbols(translation(), {"tex": 'R', "id": "R", "define": {"expr": "V_E / V_Y"}})
    entry(t, "Additive")["checks"] = {"derived": [{"lhs": {"expr": "R"}, "rhs": {"expr": "V_E / V_Y"}}]}
    d = compile_plan(t, tex(), **EVAL)
    item = items(d)["Additive"]["checks"]["derived"][0]
    assert item["lhs"] == item["rhs"] and item["lhs"]["type"] == "op"


def test_decided_by_defaults_and_is_carried_into_the_plan():
    t = translation()
    with_pred = next(a for a in t.assumptions if (a.get("checks") or {}).get("structural"))
    without = next(a for a in t.assumptions if a is not with_pred and not (a.get("checks") or {}).get("structural")
                   and not (a.get("checks") or {}).get("path_model"))
    d = compile_plan(t, tex(), **EVAL)
    by_id = items(d)
    wid = with_pred.get("box") or with_pred.get("implicit")
    oid = without.get("box") or without.get("implicit")
    assert by_id[wid]["decided_by"] == "structural" and by_id[oid]["decided_by"] == "measured"
    with_pred["decided_by"] = "measured"
    assert items(compile_plan(t, tex(), **EVAL))[wid]["decided_by"] == "measured"
    assert Plan.from_dict(compile_plan(t, tex(), **EVAL)).assumption(wid).decided_by == "measured"
    with_pred["decided_by"] = "both"
    with pytest.raises(CompileError):
        compile_plan(t, tex(), **EVAL)


# -- one symbol entry per id, per-tool define, pair-indexed relation templates, slot-typed letters ----

def test_the_plan_has_one_symbol_entry_per_id_with_a_list_of_templates():
    t = _with_symbols(translation(),
                      {"tex": ['W_{k}', 'W_{k}^{\\prime}'], "id": "W", "indices": {"k": "site"}, "psgs": "beta"},
                      {"tex": 'W^{\\circ}_{l}', "id": "W", "indices": {"l": "site"}, "psgs": "beta"})
    d = compile_plan(t, tex(), **EVAL)
    entries = [s for s in d["symbols"] if s["id"] == "W"]
    assert len(entries) == 1
    assert entries[0]["tex"] == ['W_{k}', 'W_{k}^{\\prime}', 'W^{\\circ}_{l}']
    assert entries[0]["indices"] == {"k": "site", "l": "site"}
    assert len({s["id"] for s in d["symbols"]}) == len(d["symbols"])
    assert Plan.from_dict(d).to_dict()["symbols"] == d["symbols"]


def test_a_letter_has_one_type_per_symbol_and_entries_of_an_id_agree_on_bindings():
    t = _with_symbols(translation(),
                      {"tex": 'W_{k}', "id": "W", "indices": {"k": "site"}},
                      {"tex": 'W^{\\circ}_{k}', "id": "W", "indices": {"k": "individual"}})
    assert any("index letter k" in f.message or "placeholder k" in f.message for f in sync(t, tex()).errors)
    with pytest.raises(CompileError, match="k"):
        compile_plan(t, tex(), **EVAL)
    t = _with_symbols(translation(), {"tex": 'W', "id": "W", "psgs": "beta"},
                      {"tex": 'W^{\\circ}', "id": "W", "psgs": "p"})
    with pytest.raises(CompileError, match="disagree on `psgs`"):
        compile_plan(t, tex(), **EVAL)


def test_an_older_plan_with_one_entry_per_template_is_merged_when_read():
    d = compile_plan(translation(), tex(), **EVAL)
    d = copy.deepcopy(d)
    va = next(s for s in d["symbols"] if s["id"] == "V_A")
    d["symbols"].append({**va, "tex": "V_A^{\\star}"})
    va["tex"] = "V_A^{(t)}"
    p = Plan.from_dict(d)
    assert [s.tex for s in p.symbols if s.id == "V_A"] == [["V_A^{(t)}", "V_A^{\\star}"]]


def test_a_tool_binding_may_define_a_symbol_for_that_tool_only():
    t = _with_symbols(translation(), _h_symbol(psgs="var(g)", pathmgr={"define": r'\frac{V_A^{(t)}}{V_Y^{(t)}}'}))
    c = claim(t, "eq:vy")
    c["lhs"], c["rhs"] = r'H^{(t+1)}', r'\frac{V_A^{(t+1)}}{V_Y^{(t+1)}}'
    d = compile_plan(t, _h_tex(), **EVAL)
    lhs = items(d)["eq:vy"]["lhs"]
    assert lhs["type"] == "sym" and lhs["name"] == "H"               # the shared tree keeps the symbol
    h = next(s for s in d["symbols"] if s["id"] == "H")
    assert h["bindings"]["psgs"] == "var(g)"                          # psgs keeps its own binding
    pm = h["bindings"]["pathmgr"]["define"]
    assert pm["source"] == r'\frac{V_A^{(t)}}{V_Y^{(t)}}' and ex.from_json(pm["tree"]).op == "div"
    plan = Plan.from_dict(d)
    sub = plan.substitute_for("pathmgr", ex.from_json(lhs))
    assert sub.op == "div"
    assert [(a.name, dict(a.indices)) for a in sub.args] == [("V_A", {"t": "t+1"}), ("V_Y", {"t": "t+1"})]
    assert plan.substitute_for("psgs", ex.from_json(lhs)).name == "H"       # not defined for psgs


def test_tool_defines_chain_through_other_definitions_and_cycles_are_errors():
    t = _with_symbols(translation(),
                      {"tex": 'R', "id": "R", "define": {"expr": "V_E / V_Y"}},
                      {"tex": 'S', "id": "S", "psgs": "var(g)", "pathmgr": {"define": {"expr": "R + 1"}}})
    d = compile_plan(t, tex(), **EVAL)
    s = next(x for x in d["symbols"] if x["id"] == "S")
    assert ex.to_text(ex.from_json(s["bindings"]["pathmgr"]["define"]["tree"])) == "V_E/V_Y + 1"
    t = _with_symbols(translation(),
                      {"tex": 'R', "id": "R", "pathmgr": {"define": {"expr": "S * 2"}}},
                      {"tex": 'S', "id": "S", "pathmgr": {"define": {"expr": "R + 1"}}})
    with pytest.raises(CompileError, match="cycle: R -> S -> R"):
        compile_plan(t, tex(), **EVAL)
    t = _with_symbols(translation(), {"tex": 'R', "id": "R", "define": {"expr": "V_E"},
                                      "pathmgr": {"define": {"expr": "V_Y"}}})
    assert any("bindings or `define`, not both" in f.message for f in sync(t, tex()).errors)
    t = _with_symbols(translation(), {"tex": 'R', "id": "R", "spec": {"define": {"expr": "V_Y"}}})
    assert any("takes no `define`" in f.message for f in sync(t, tex()).errors)


def test_a_relation_template_expands_for_a_pair_indexed_claim():
    sc = {"t": {"kind": "path_model", "spec": {"pedigree": {"relation": "$R"}}}}
    sets = {"close_family": ["a", "b"]}
    out, exp, lists, errs = expand_templates(sc, [("c", {"(i, j)": "close_family"}, ["t"])], sets)
    assert exp == {"t": ["t@a", "t@b"]} and lists == {"c": ["t@a", "t@b"]} and errs == []
    assert out["t@b"]["spec"]["pedigree"] == {"relation": "b"}
    out, exp, lists, errs = expand_templates(sc, [("c", {"(i,j)": "full_siblings", "t": "generations"}, ["t"])],
                                             sets)                  # one relation, no set
    assert lists == {"c": ["t@full_siblings"]} and errs == []
    # the plain form still wins when a claim has both
    _, _, lists, _ = expand_templates(sc, [("c", {"R": "close_family", "(i, j)": "mates"}, ["t"])], sets)
    assert lists == {"c": ["t@a", "t@b"]}
    _, _, _, errs = expand_templates(sc, [("c", {"i": "individuals"}, ["t"])], sets)
    assert "pair" in errs[0]


def test_a_pair_claim_compiles_against_a_relation_template():
    t = translation()
    c = claim(t, "g-by-relation")
    c["for"] = {"(i, j)": "close_family"}
    c["lhs"], c["rhs"] = {"expr": "var(g)"}, {"expr": "V_A"}
    d = compile_plan(t, tex(), **EVAL)
    names = [n for n in d["scenarios"] if n.startswith("relation_motif@")]
    assert items(d)["g-by-relation"]["scenarios"] == ["rm"] + names and len(names) == 3
    for n in names:
        assert d["scenarios"][n]["spec"]["pedigree"] == {"relation": n.split("@")[1]}


def test_a_letter_means_what_the_slot_it_fills_says():
    # `m` is the maternal origin in the origin slot and the mother (a declared relative) in the
    # individual slot, so one letter serves both without a clash
    t = _with_symbols(translation(), {"tex": 'x^{(u)}_{ik}', "id": "x_allele",
                                      "indices": {"u": "origin", "i": "individual", "k": "site"}})
    c = claim(t, "var-x")
    c["lhs"], c["rhs"] = r'x^{(m)}_{ik}', r'x_{mk}'
    c["for"], c["individuals"], c["scenarios"] = {"i": "individuals", "k": "sites"}, {"m": "m(i)"}, ["rm"]
    c["methods"] = ["simulation"]
    c["quote"] = r'Standardized alleles always have a variance of $x^{(m)}_{ik} = x_{mk}$.'
    doc = tex(r'\Var[x_{ik}] = 1$', r'x^{(m)}_{ik} = x_{mk}$')
    d = compile_plan(t, doc, **EVAL)
    lhs = ex.from_json(items(d)["var-x"]["lhs"])
    assert dict(lhs.indices) == {"u": "m", "i": "i", "k": "k"}
    # an origin *placeholder* letter that `for` binds as an individual is still a clash
    tree = ex.Sym("x_allele", (("u", "i"), ("i", "i"), ("k", "k")))
    slots = {"x_allele": {"u": "origin", "i": "individual", "k": "site"}}
    _, errs = bind_tree(tree, {"i": "individual", "k": "site"}, {"origin": {"m", "p"}}, slots)
    assert any("individual index but fills the origin slot u" in e for e in errs)
    tree = ex.Sym("x_allele", (("u", "m"), ("i", "i"), ("k", "k")))
    _, errs = bind_tree(tree, {"i": "individual", "k": "site", "m": "individual"}, {"origin": {"m", "p"}}, slots)
    assert errs == []


def test_checks_equilibrium_is_true_and_round_trips():
    t = translation()
    entry(t, "Large-N")["checks"]["equilibrium"] = True
    d = compile_plan(t, tex(), commit="abc123", **EVAL)
    assert items(d)["Large-N"]["checks"]["equilibrium"] is True
    bad = translation()
    entry(bad, "Large-N")["checks"]["equilibrium"] = "yes"
    assert any("checks.equilibrium" in f.message for f in sync(bad, tex()).of_kind("bad_entry"))
