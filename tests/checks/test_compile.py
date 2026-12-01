"""The sync report and the plan compiler (design sections 5.3 to 5.7) on the copy of
relative_covariance.tex (psgw commit f0d1518) with a fixture translation."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from popstatgensim.checks.core import expr as ex
from popstatgensim.checks.core.compile import (CompileError, Translation, analyze, bind_tree,
                                               compile_plan, expand_templates, sync)
from popstatgensim.checks.core.plan import Plan
from popstatgensim.checks.core.texdoc import TexDoc

pytest.importorskip("yaml")
from popstatgensim.checks.translation import evaluators, load_translation  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
TRANSLATION = FIXTURES / "translation"
TIMELINE = json.loads((FIXTURES / "psgw_v2_timeline.json").read_text())
CHANGE_OLD = "\\tfrac12 g_{m(i)} + \\tfrac12 g_{p(i)} + g^{\\perp}_i"
CHANGE_NEW = "\\tfrac13 g_{m(i)} + \\tfrac12 g_{p(i)} + g^{\\perp}_i"
TEX_TEXT = (FIXTURES / "relative_covariance.tex").read_text()
BASE_T = load_translation(TRANSLATION)
EVAL = evaluators()


def translation() -> Translation:
    return copy.deepcopy(BASE_T)


def tex(old: str | None = None, new: str = "") -> TexDoc:
    """The document, with one edit (the edited text must occur exactly once)."""
    text = TEX_TEXT
    if old is not None:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return TexDoc.from_text(text)


def kinds(report) -> set[str]:
    return {f.kind for f in report.findings}


def stub(verdicts=None):
    """Evaluators that do not need the simulator."""
    return {"complete": lambda s: {"completed": s},
            "structural": lambda p, spec: {"verdict": "holds", "because": []},
            "path_model": lambda p, spec: {"verdict": "holds", "because": []}}


# -- the acceptance run on the real document -------------------------------------------------------

@pytest.fixture(scope="module")
def plan_dict():
    return compile_plan(translation(), tex(), commit="f0d1518", **EVAL)


def test_the_fixture_translation_is_in_sync_with_the_document():
    report = sync(translation(), tex())
    assert report.ok(strict=True), report.format()
    c = report.coverage
    assert c["boxes"] == 34 and c["boxes_translated"] == 34 and c["boxes_untranslated"] == 0
    assert c["displays"] == 94 and c["displays_unclassified"] == 0
    assert c["displays_claims"] + c["displays_definitions"] + c["displays_skipped"] + c["displays_in_boxes"] == 94


def test_all_34_boxes_found_and_ordered_as_in_the_inventory(plan_dict):
    items = [i for i in plan_dict["items"] if i["kind"] == "assumption" and i["label"] != "I5"]
    assert [i["label"] for i in items] == [r["id"] for r in sorted(TIMELINE, key=lambda r: r["start"])]
    assert len([i for i in items if i["assumption_kind"] != "implicit"]) == 34
    assert [i["position"] for i in plan_dict["items"]] == sorted(i["position"] for i in plan_dict["items"])
    doc = TexDoc.from_text(TEX_TEXT)
    assert [doc.line_of(i["start"]) for i in items] == [r["start"] for r in sorted(TIMELINE, key=lambda r: r["start"])]


def _expected_in_force(line: int, conventions: dict) -> set[str]:
    """The inventory's timeline restated from the fixture, independently of the compiler. Partial
    revocations (the three boxes the text says assortative mating breaks) leave the assumption in
    force; Effects-genotype-independence ends with Random-mating (a ruling, provisional)."""
    start = {r["id"]: r["start"] for r in TIMELINE}
    out = set()
    for r in TIMELINE:
        end = math.inf
        if r["id"] == "No-mutation":
            end = start["No-recent-mutation"]
        elif "ends" in r and "position" in r["ends"]:
            end = r["ends"]["position"]
        if conventions.get("well_behaved_scope") == "section" and "section_end" in r:
            end = r["section_end"]
        if r["start"] < line < end:
            out.add(r["id"])
    ruled = {"Effects-genotype-independence": start["Effects-genotype-independence"]}
    if line > 1470 and "Effects-genotype-independence" in out:
        out.discard("Effects-genotype-independence")
    if line <= ruled["Effects-genotype-independence"]:
        out.discard("Effects-genotype-independence")
    return out


@pytest.mark.parametrize("conventions", [{}, {"breaks": "in_force"}, {"well_behaved_scope": "section"}])
def test_the_compiled_in_force_timeline_equals_the_inventorys(conventions):
    t = translation()
    t.document["conventions"] = {**t.document["conventions"], **conventions}
    d = compile_plan(t, tex(), **EVAL)
    plan = Plan.from_dict(d)
    doc = TexDoc.from_text(TEX_TEXT)
    starts = [0] + [m + 1 for m, c in enumerate(TEX_TEXT) if c == "\n"]
    for line in (100, 300, 550, 600, 697, 699, 960, 1182, 1190, 1469, 1471, 1475, 1500, 1550, 1583,
                 1585, 1587, 1600, 1700, 2000):
        got = {a.id for a in plan.in_force_at(starts[line - 1])} - {"I5"}
        assert got == _expected_in_force(line, {**t.document["conventions"]}), line
    assert doc.line_of(plan.assumption("Random-mating").anchor.pos) == 1159
    # "breaks" is a revocation for the pairs the text names, or (in_force) not at all
    env = plan.assumption("Env-indep")
    expect = ["mates"] if t.document["conventions"]["breaks"] == "revokes" else []
    assert plan.except_pairs(env, starts[1700 - 1]) == expect
    assert plan.except_pairs(env, starts[1585 - 1]) == []


def test_the_plan_is_strict_json_and_round_trips_through_the_plan_model(plan_dict):
    text = json.dumps(plan_dict, allow_nan=False)
    d = json.loads(text)
    assert d["schema"] == "psgs.plan/1"
    again = Plan.from_dict(d).to_dict()
    plain = [i for i in d["items"] if i["kind"] != "definition"]
    for i in plain:                      # the compiler adds position-dependent verdicts to claims
        for entry in i["in_force"]:
            entry.pop("structural", None)
    assert again["items"] == plain
    assert again["scenarios"] == d["scenarios"] and again["symbols"] == d["symbols"]


def test_document_block_and_definitions(plan_dict):
    doc = plan_dict["document"]
    assert doc["digest"] == TexDoc.from_text(TEX_TEXT).digest and doc["commit"] == "f0d1518"
    assert doc["sync"] == {"errors": 0, "warnings": 0, "notes": 0}
    assert doc["coverage"]["boxes_translated"] == 34
    defs = [i for i in plan_dict["items"] if i["kind"] == "definition"]
    assert len(defs) == 74 and all(i["in_force"] == [] for i in defs)


def test_claims_are_trees_and_sums_over_sites_have_null_bounds(plan_dict):
    items = {i["label"]: i for i in plan_dict["items"]}
    for i in plan_dict["items"]:
        if i["kind"] == "claim" and i["status"] == "active" and i["claim_kind"] == "quantitative":
            ex.from_json(i["lhs"]), ex.from_json(i["rhs"])
    rhs = items["eq:genetic-value"]["rhs"]
    assert rhs["type"] == "sum" and rhs["over"] == "site" and rhs["lower"] is None and rhs["upper"] is None
    gamma = ex.from_json(items["eq:gamma-from-D"]["rhs"])
    sums = [n for n in ex.walk(gamma) if isinstance(n, ex.Sum)]
    assert [(s.index, s.over, s.excluding) for s in sums] == [("l", "site", "k"), ("l", "site", None)]
    assert items["eq:D-gametic"]["options"]["qualifier"].replace(" ", "") == "\\text{forall}t"
    assert items["var-std-allele"]["lhs"]["type"] == "stat"          # the escape hatch
    assert items["hierarchy-of-information"]["claim_kind"] == "qualitative"
    assert items["eq:ibs"]["status"] == "todo" and items["eq:ibs"]["lhs"] is None


def test_symbols_carry_bindings_and_size_of(plan_dict):
    syms = {(s["id"], s["tex"]): s for s in plan_dict["symbols"]}
    m = syms[("M", "M")]
    assert m["size_of"] == "site"
    va = syms[("V_A", "\\VAt")]
    assert va["bindings"] == {"psgs": "var(g)", "pathmgr": {"symbol": "V_A", "generation": "t"}}
    assert syms[("rho_y", "\\rho_y")]["bindings"]["spec"].startswith("population.schedule")
    assert sum(1 for s in plan_dict["symbols"] if s["id"] == "V_A") == 2


# -- structural verdicts ---------------------------------------------------------------------------

def test_every_assumption_has_a_verdict_for_every_scenario(plan_dict):
    scenarios = set(plan_dict["scenarios"])
    for i in plan_dict["items"]:
        if i["kind"] == "assumption":
            assert set(i["structural"]) == scenarios, i["label"]
            for v in i["structural"].values():
                assert v["verdict"] in ("holds", "violated", "by_construction", "assumed", "not_evaluated")


def test_structural_verdicts_of_the_fixture_scenarios(plan_dict):
    by = {i["label"]: i["structural"] for i in plan_dict["items"] if i["kind"] == "assumption"}
    assert by["Random-mating"]["rm"]["verdict"] == "holds"
    assert by["Random-mating"]["am_from_rm"]["verdict"] == "violated"
    assert by["Random-mating"]["am_from_rm"]["because"][0]["path"].endswith("mating.assortment")
    assert by["Primary-AM"]["rm"]["verdict"] == "violated" and by["Primary-AM"]["am_from_rm"]["verdict"] == "holds"
    assert by["Independent-assortment"]["rm_linked"]["verdict"] == "violated"
    assert by["Independent-assortment"]["rm"]["verdict"] == "holds"
    assert by["Biallelic"]["rm"]["verdict"] == "by_construction"
    assert by["Large-Ne"]["rm"]["verdict"] == "not_evaluated"          # no structural predicate
    # path models: a predicate over the spec, or assumed
    assert by["Random-mating"]["mates_t0"]["verdict"] == "violated"
    assert by["Random-mating"]["relation_motif@full_siblings"]["verdict"] == "holds"
    assert by["Additive-phenotype"]["mates_t0"]["verdict"] == "assumed"
    assert by["Additive-phenotype"]["fig_step_sib"]["verdict"] == "not_evaluated"      # a pedigree


def test_profiles_that_disagree_give_the_worst_verdict_with_the_profile_named():
    t = translation()
    t.scenarios["rm"]["profiles"]["full"] = copy.deepcopy(t.scenarios["am_from_rm"]["profiles"]["toy"])
    d = compile_plan(t, tex(), **EVAL)
    v = next(i for i in d["items"] if i["label"] == "Random-mating")["structural"]["rm"]
    assert v["verdict"] == "violated" and {b["profile"] for b in v["because"]} == {"full"}


def test_completed_specs_are_written_for_each_profile(plan_dict):
    rm = plan_dict["scenarios"]["rm"]
    assert rm["kind"] == "simulation" and rm["replicates"] == 4 and set(rm["profiles"]) == {"toy", "full"}
    assert isinstance(rm["profiles"]["toy"]["population"]["seed"], int)
    assert rm["profiles"]["toy"]["population"]["genome"]["n_sites"] == 100
    assert rm["profiles"]["full"]["population"]["genome"]["n_sites"] == 2000
    assert plan_dict["scenarios"]["fig_step_sib"]["kind"] == "pedigree" and "profiles" not in plan_dict["scenarios"]["fig_step_sib"]


def test_a_missing_evaluator_is_an_error_not_a_silent_skip():
    with pytest.raises(CompileError, match="no `structural` evaluator"):
        compile_plan(translation(), tex(), complete=lambda s: s)
    with pytest.raises(CompileError, match="needs `complete`"):
        compile_plan(translation(), tex())


# -- relation templates ----------------------------------------------------------------------------

def test_a_relation_template_expands_to_one_scenario_per_relation(plan_dict):
    names = [n for n in plan_dict["scenarios"] if n.startswith("relation_motif")]
    assert names == [f"relation_motif@{r}" for r in ("full_siblings", "half_siblings", "parent_offspring")]
    assert "relation_motif" not in plan_dict["scenarios"]
    for n in names:
        spec = plan_dict["scenarios"][n]["spec"]
        assert spec["pedigree"] == {"relation": n.split("@")[1]}
    claim = next(i for i in plan_dict["items"] if i["label"] == "eq:kinship-degree")
    assert claim["scenarios"] == ["rm"] + names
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


# -- the seven findings of the sync report ---------------------------------------------------------

def test_finding_1_a_stale_anchor_missing_or_ambiguous():
    t = translation()
    t.assumptions.append({"box": "A-box-that-is-gone"})
    t.claims[0]["label"] = "eq:no-such-label"
    t.claims[1] = {**{k: v for k, v in t.claims[1].items() if k != "label"}, "quote": "we"}
    t.assumptions[0]["ends"] = {"revoked_at": {"quote": "words that never occur in the document"}}
    r = sync(t, tex())
    stale = r.of_kind("stale_anchor")
    assert len(stale) == 4 and not r.ok()
    msgs = " | ".join(f.message for f in stale)
    assert "no assumption or approximation box" in msgs and "no \\label{eq:no-such-label}" in msgs
    assert "occurs" in msgs and "never occur" in msgs or "does not occur" in msgs
    with pytest.raises(CompileError) as e:
        compile_plan(t, tex(), **EVAL)
    assert e.value.report.of_kind("stale_anchor")


def test_finding_1_also_when_the_document_changed():
    # the sentence an entry quotes was reworded in the .tex
    r = sync(translation(), tex("We now explicitly revoke the", "We now revoke the"))
    assert [f.subject for f in r.of_kind("stale_anchor")] == [
        "assumption Random-mating ends.revoked_at", "assumption Effects-genotype-independence ends.revoked_at"]


def test_finding_2_an_untranslated_box_is_a_warning():
    t = translation()
    t.assumptions = [a for a in t.assumptions if a.get("box") != "Large-Ne"]
    r = sync(t, tex())
    assert [f.subject for f in r.of_kind("untranslated_box")] == ["Large-Ne"]
    assert r.ok() and not r.ok(strict=True) and r.coverage["boxes_untranslated"] == 1
    # a new box in the document is found the same way
    new = "\\begin{assumption}{Brand-new}{A new box}\nSomething.\n\\related{x}\n\\end{assumption}\n"
    r = sync(translation(), tex("\\subsection{Hierarchy of information}", new + "\\subsection{Hierarchy of information}"))
    assert [f.subject for f in r.of_kind("untranslated_box")] == ["Brand-new"]


def test_a_todo_or_skipped_box_is_translated_but_not_counted_active():
    t = translation()
    t.assumptions[0].update(status="todo")
    t.assumptions[1].update(status="skip", reason="not meaningful here")
    r = sync(t, tex())
    assert r.ok(strict=True)
    assert r.coverage["boxes_todo"] == 1 and r.coverage["boxes_skip"] == 1 and r.coverage["boxes_translated"] == 32


def test_finding_3_a_labeled_display_that_is_nothing_is_a_warning():
    t = translation()
    t.definitions.remove({"label": "eq:centered"})
    r = sync(t, tex())
    assert [f.subject for f in r.of_kind("unclassified_display")] == ["eq:centered"]
    assert r.ok() and not r.ok(strict=True)
    # a claim, or a skip, covers a display as well
    t.claims.append({"label": "eq:centered", "status": "skip", "reason": "a definition"})
    assert sync(t, tex()).ok(strict=True)


def test_finding_4_a_claim_whose_quoted_latex_changed():
    r = sync(translation(), tex(CHANGE_OLD, CHANGE_NEW))
    f = r.of_kind("changed_equation")
    assert len(f) >= 1 and f[0].subject == "claim eq:g-transmit" and not r.ok()
    assert f[0].line is not None
    with pytest.raises(CompileError):
        compile_plan(translation(), tex(CHANGE_OLD, CHANGE_NEW), **EVAL)


def test_finding_4_does_not_fire_for_spacing_or_sizing_edits():
    r = sync(translation(), tex("\\rho_y\\,\\frac{\\VAt}{\\VYt}", "\\rho_y \\frac{\\VAt}{\\VYt}"))
    assert r.ok(strict=True)


def test_finding_5_a_symbol_the_table_does_not_have():
    t = translation()
    t.symbols = [s for s in t.symbols if s["id"] != "gamma"]
    r = sync(t, tex())
    f = r.of_kind("unknown_symbol")
    assert {x.subject for x in f} >= {"claim eq:gamma-from-D", "claim eq:hsq-t"} and not r.ok()
    assert "not in the symbol table" in f[0].message


def test_finding_6_an_assumption_cited_just_before_a_claim_but_not_in_rests_on():
    t = translation()
    claim = next(c for c in t.claims if c.get("label") == "eq:hsq-t")
    claim["rests_on"] = ["Primary-AM"]
    r = sync(t, tex())
    f = r.of_kind("missing_rests_on")
    assert [(x.subject, x.message.split()[0]) for x in f] == [("eq:hsq-t", "GE-indep-within")]
    assert f[0].severity == "note" and r.ok(strict=True)


def test_finding_7_an_entry_inside_a_do_not_edit_block_is_not_in_force():
    t = translation()
    t.assumptions.append({"implicit": "M-draft", "quote": "The structure of all mating models should allow",
                          "statement": "draft"})
    t.claims.append({"id": "draft-claim", "quote": "All populations require a", "lhs": {"expr": "1"},
                     "rhs": {"expr": "1"}})
    r = sync(t, tex())
    assert {f.subject for f in r.of_kind("do_not_edit")} == {"M-draft", "draft-claim"}
    assert r.ok(strict=True)
    d = compile_plan(t, tex(), **EVAL)
    items = {i["label"]: i for i in d["items"]}
    assert items["M-draft"]["excluded"] is True
    assert "M-draft" not in {x["id"] for x in items["eq:rhog-t"]["in_force"]}
    assert items["draft-claim"]["status"] == "skip" and "do-not-edit" in items["draft-claim"]["reason"]


def test_each_finding_has_its_own_kind_and_the_failing_ones_fail():
    expected = {"stale_anchor": True, "changed_equation": True, "unknown_symbol": True,
                "untranslated_box": False, "unclassified_display": False,
                "missing_rests_on": False, "do_not_edit": False}
    from popstatgensim.checks.core.texdoc import Finding

    for kind, fails in expected.items():
        sev = Finding(kind, "x", "m").severity
        assert (sev == "error") == fails, kind


# -- binding rules ---------------------------------------------------------------------------------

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
    tree = ex.Sum("l", sym("beta", k="l"))
    out, errs = bind(tree)
    assert errs == [] and out.over == "site"
    out, errs = bind(ex.Sum("s", sym("V_A", t="s")))
    assert errs == [] and out.over == "generation"
    out, errs = bind(ex.Sum("l", sym("beta", k="l"), over="generation"))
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
    next(c for c in t.claims if c.get("label") == "eq:genetic-value")["for"] = {}
    r = sync(t, tex())
    msgs = [f.message for f in r.of_kind("unparsable_equation")]
    assert any("neither bound by a sum nor a key of `for`" in m and "'i'" in m for m in msgs)
    assert not r.ok()
    t = translation()
    next(c for c in t.claims if c.get("label") == "eq:gamma-from-D")["for"] = {"t": "generations", "k": "individuals"}
    assert any("individual index but fills the site slot" in f.message for f in sync(t, tex()).errors)


def test_for_letters_and_relation_sets_are_checked():
    t = translation()
    next(c for c in t.claims if c.get("label") == "eq:g-transmit")["for"] = {"i": "no_such_set"}
    r = sync(t, tex())
    assert any("not an index set" in f.message for f in r.of_kind("bad_entry"))


# -- malformed entries -----------------------------------------------------------------------------

def test_malformed_entries_are_bad_entry_findings():
    t = translation()
    t.assumptions[0]["typo_key"] = 1
    t.assumptions[1]["expect"] = {"rm": "maybe"}
    t.claims[0]["relation"] = "<="
    t.claims[1]["methods"] = ["divination"]
    t.claims.append(dict(t.claims[2]))
    t.symbols[0]["pathmgr_binding"] = "x"
    r = sync(t, tex())
    msgs = " | ".join(f.message for f in r.of_kind("bad_entry"))
    for part in ("unknown key(s) ['typo_key']", "expect[rm]", "relation '<='", "unknown method", "listed twice",
                 "unknown key(s) ['pathmgr_binding']"):
        assert part in msgs, part
    assert not r.ok()


def test_references_to_unknown_ids_and_scenarios_stop_the_compile():
    t = translation()
    next(a for a in t.assumptions if a.get("box") == "Large-Ne")["justifies"] = ["Nope"]
    next(c for c in t.claims if c.get("label") == "eq:var-x")["scenarios"] = ["no_such_scenario"]
    with pytest.raises(CompileError) as e:
        compile_plan(t, tex(), **EVAL)
    text = str(e.value)
    assert "justifies unknown assumption 'Nope'" in text and "unknown scenario 'no_such_scenario'" in text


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
    next(a for a in t.assumptions if a.get("box") == "No-mutation")["kind"] = "assumption"
    assert any("disagrees with the document" in f.message for f in sync(t, tex()).of_kind("bad_entry"))


# -- the translation as data -----------------------------------------------------------------------

def test_the_yaml_layer_reads_on_as_a_key_not_a_boolean():
    sheet = BASE_T.scenarios["am_from_rm"]["profiles"]["toy"]["population"]["schedule"][1]
    assert sheet["mating"]["assortment"] == {"on": "y", "r": 0.4}
    assert BASE_T.literals == {"origin": ["m", "p"], "individual": ["m", "p", "o"]}
    assert any(s["id"] == "M" and s.get("size_of") == "site" for s in BASE_T.symbols)


def test_translation_accepts_a_bare_symbol_list_with_a_literals_entry():
    t = Translation.from_dict({"symbols": [{"tex": "x", "id": "x"}, {"literals": {"origin": ["m"]}}]})
    assert t.literals == {"origin": ["m"]} and len(t.symbols) == 1
    with pytest.raises(CompileError, match="unknown translation section"):
        Translation.from_dict({"clams": []})


def test_an_expr_side_in_a_derived_check_is_parsed_to_a_tree(plan_dict):
    a = next(i for i in plan_dict["items"] if i["label"] == "Random-mates-unrelated")
    lhs = a["checks"]["derived"][0]["lhs"]
    assert lhs["type"] == "stat" and ex.to_text(ex.from_json(lhs)).startswith("mean(")
    bad = translation()
    next(x for x in bad.assumptions if x.get("box") == "Random-mates-unrelated")["checks"]["derived"][0]["lhs"] = {"expr": "mean(("}
    assert any("checks.derived[0].lhs" in f.message for f in sync(bad, tex()).of_kind("bad_entry"))


def test_compile_runs_without_touching_a_file_system_layer():
    """compile_plan takes plain data and passed-in functions only."""
    d = compile_plan(translation().__dict__ and translation(), tex(), **stub())
    assert d["scenarios"]["rm"]["profiles"]["toy"] == {"completed": BASE_T.scenarios["rm"]["profiles"]["toy"]}
    v = next(i for i in d["items"] if i["label"] == "Large-Ne")["structural"]
    assert v["rm"]["verdict"] == "not_evaluated"


def test_the_working_copy_in_psgw_can_be_read_when_present():
    live = Path("/n/groups/price/nuno/popstatgenwriteups/writeups/statistical_genetics/"
                "relative_covariance/relative_covariance.tex")
    if not live.exists():
        pytest.skip("psgw working copy not available")
    doc = TexDoc.from_file(live)          # read only
    report = sync(translation(), doc)
    assert report.coverage["boxes"] == len(doc.boxes)


# -- compile determinism, evaluator failures, the command line ---------------------------------------

def test_compiling_twice_gives_the_same_plan(plan_dict):
    assert compile_plan(translation(), tex(), commit="f0d1518", **EVAL) == plan_dict


def test_a_predicate_that_cannot_be_evaluated_names_the_assumption_and_scenario():
    t = translation()
    next(a for a in t.assumptions if a.get("box") == "Random-mating")["checks"]["path_model"] = \
        {"path": "mating.no_such_field", "is_null": True}
    with pytest.raises(CompileError, match=r"assumption Random-mating, scenario mates_t0: the predicate "
                                           r"could not be evaluated: PredicateError"):
        compile_plan(t, tex(), **EVAL)


def test_check_sync_and_compile_on_the_command_line(tmp_path, capsys):
    from popstatgensim.cli import main

    assert main(["check", "sync", str(TRANSLATION), "--strict"]) == 0
    assert capsys.readouterr().out.strip().startswith("coverage:")
    out = tmp_path / "plan.json"
    assert main(["check", "compile", str(TRANSLATION), "-o", str(out), "--commit", "f0d1518"]) == 0
    d = json.loads(out.read_text())
    assert d["schema"] == "psgs.plan/1" and d["document"]["commit"] == "f0d1518"
    # a working copy that changed an equation: sync fails (exit 1) and says which claim
    edited = tmp_path / "edited.tex"
    edited.write_text(TEX_TEXT.replace(CHANGE_OLD, CHANGE_NEW))
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited)]) == 1
    text = capsys.readouterr().out
    assert "changed_equation" in text and "eq:g-transmit" in text
    assert main(["check", "compile", str(TRANSLATION), "--tex", str(edited)]) == 1
    assert "the translation has errors" in capsys.readouterr().err
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_coverage_warnings_fail_only_with_strict(tmp_path, capsys):
    from popstatgensim.cli import main

    edited = tmp_path / "more.tex"
    new = "\\begin{assumption}{Brand-new}{A new box}\nSomething.\n\\related{x}\n\\end{assumption}\n"
    edited.write_text(TEX_TEXT.replace("\\subsection{Hierarchy of information}",
                                       new + "\\subsection{Hierarchy of information}"))
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited)]) == 0
    assert main(["check", "sync", str(TRANSLATION), "--tex", str(edited), "--strict"]) == 1
    assert "untranslated_box" in capsys.readouterr().out


# -- the rulings: partial revocation, clauses, defaults ----------------------------------------------

def test_default_tolerances_are_the_approved_ones(plan_dict):
    assert plan_dict["tolerance"] == {"z": 3, "exact": {"rel": 0.02}, "approx": {"rel": 0.05},
                                      "correlation": {"abs": 0.01}}
    t = translation()
    t.document["tolerance"] = {"z": 2}
    assert compile_plan(t, tex(), **EVAL)["tolerance"]["z"] == 2
    t.document.pop("tolerance")
    assert compile_plan(t, tex(), **EVAL)["tolerance"]["exact"] == {"rel": 0.02}


def test_breaks_is_a_partial_revocation_for_mates(plan_dict):
    by = {i["label"]: i for i in plan_dict["items"]}
    assert plan_dict["conventions"]["breaks"] == "revokes"
    for aid in ("GE-indep-across", "GE-joint-indep-across", "Env-indep"):
        item = by[aid]
        assert item["ends"] == {"kind": "never"}                     # still in force for other pairs
        (pe,) = item["partial_ends"]
        assert pe["kind"] == "revoked_at" and pe["pairs"] == ["mates"] and pe["when"] == {"breaks": "revokes"}
        assert pe["anchor"]["kind"] == "quote" and isinstance(pe["position"], int)
    # a claim before the sentence rests on them for all pairs, a claim after it for non-mates only
    early = {e["id"]: e["except_pairs"] for e in by["eq:var-x"]["in_force"]}
    late = {e["id"]: e["except_pairs"] for e in by["eq:rhog-t"]["in_force"]}
    assert early.get("Env-indep") in (None, []) and late["Env-indep"] == ["mates"]
    assert late["GE-indep-across"] == ["mates"] and late["Additive-phenotype"] == []
    # Random-mating is revoked outright; so is the provisional entry whose text says "no assortative mating"
    assert by["Random-mating"]["ends"]["kind"] == "revoked_at" and "pairs" not in by["Random-mating"]["ends"]
    eg = by["Effects-genotype-independence"]
    assert eg["ends"]["kind"] == "revoked_at"
    assert eg["ends"]["position"] == by["Random-mating"]["ends"]["position"]
    assert "until section 3" in eg["provisional"] and by["Large-Ne"]["provisional"] is None


def test_breaks_in_force_drops_the_partial_ends():
    t = translation()
    t.document["conventions"]["breaks"] = "in_force"
    d = compile_plan(t, tex(), **EVAL)
    by = {i["label"]: i for i in d["items"]}
    assert by["Env-indep"]["partial_ends"] == []
    assert all(e["except_pairs"] == [] for e in by["eq:rhog-t"]["in_force"])


def test_unrelated_mates_and_max_mrcas_hold_for_the_whole_document(plan_dict):
    by = {i["label"]: i for i in plan_dict["items"]}
    assert plan_dict["conventions"]["well_behaved_scope"] == "document"
    assert by["Unrelated-mates"]["ends"] == {"kind": "never"} and by["Max-MRCAs"]["ends"] == {"kind": "never"}
    late = {e["id"] for e in by["eq:rhog-t"]["in_force"]}
    assert {"Unrelated-mates", "Max-MRCAs", "Random-mates-unrelated"} <= late
    # Random-mates-unrelated is justified by the other two and is not revoked: no conflict is reported
    assert by["Random-mating"]["justifies"] == ["Random-mates-unrelated"]
    assert by["Large-Ne"]["justifies"] == ["Random-mates-unrelated"]
    assert by["Random-mates-unrelated"]["ends"] == {"kind": "never"}
    assert "conflict" not in " ".join(f.message for f in sync(translation(), tex()).findings)
    assert "Random mating and random mating between the sexes" in plan_dict["document"]["notes"]["Random-mating"]


def test_structural_clauses_are_dropped_where_their_pairs_are_revoked(plan_dict):
    by = {i["label"]: i for i in plan_dict["items"]}
    env = by["Env-indep"]
    # over the full domain the assortment clause (mates) is violated in am_from_rm
    full = env["structural"]["am_from_rm"]
    assert full["verdict"] == "violated" and full["because"][0]["pairs"] == ["mates"]
    assert env["structural"]["rm"]["verdict"] == "holds"
    # after the sentence, the mates clause is dropped and the remaining one holds
    claim = by["eq:rhog-t"]
    entry = next(e for e in claim["in_force"] if e["id"] == "Env-indep")
    assert entry["structural"] == {"am_from_rm": {"verdict": "holds", "because": []}}
    # before the sentence nothing is dropped: the full-domain verdict is carried
    early = next(e for e in by["eq:var-x"]["in_force"] if e["id"] == "Random-mating")
    assert early["structural"] == {"rm": by["Random-mating"]["structural"]["rm"]}
    # a bare predicate is a single clause over all pairs, and keeps its verdict at every position
    rm_entry = next(e for e in claim["in_force"] if e["id"] == "Additive-phenotype")
    assert rm_entry["structural"]["am_from_rm"] == by["Additive-phenotype"]["structural"]["am_from_rm"]
    # assumption items carry no position-dependent map; claims list only the scenarios they name
    assert "structural" not in by["Env-indep"]["in_force"][0]
    assert set(entry["structural"]) == set(claim["scenarios"])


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
    next(a for a in t.assumptions if a.get("box") == "Env-indep")["checks"]["structural"] = [{"pairs": ["mates"]}]
    assert any("checks.structural" in f.message for f in sync(t, tex()).of_kind("bad_entry"))


def test_a_clause_dropped_everywhere_is_not_evaluated_there():
    t = translation()
    a = next(x for x in t.assumptions if x.get("box") == "Env-indep")
    a["checks"]["structural"] = [{"pairs": ["mates"], "predicate": {"named": "mating.no_assortment", "args": {"phase": "all"}}}]
    d = compile_plan(t, tex(), **EVAL)
    claim = next(i for i in d["items"] if i["label"] == "eq:rhog-t")
    v = next(e for e in claim["in_force"] if e["id"] == "Env-indep")["structural"]["am_from_rm"]
    assert v["verdict"] == "not_evaluated" and "revoked for these pairs" in v["because"][0]["reason"]
    assert next(i for i in d["items"] if i["label"] == "Env-indep")["structural"]["am_from_rm"]["verdict"] == "violated"


def test_clause_pairs_may_name_a_relation_set():
    t = translation()
    a = next(x for x in t.assumptions if x.get("box") == "Env-indep")
    a["partial_ends"][0]["pairs"] = ["close_family", "mates"]
    a["checks"]["structural"][1]["pairs"] = ["close_family"]
    d = compile_plan(t, tex(), **EVAL)
    late = next(e for e in next(i for i in d["items"] if i["label"] == "eq:rhog-t")["in_force"] if e["id"] == "Env-indep")
    assert late["except_pairs"] == ["full_siblings", "half_siblings", "parent_offspring", "mates"]
    assert late["structural"]["am_from_rm"]["verdict"] == "holds"      # the set lies inside except_pairs


def test_a_partial_end_needs_a_derived_check_indexed_by_relation_that_covers_it():
    t = translation()
    a = next(x for x in t.assumptions if x.get("box") == "Env-indep")
    a["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j])"}, "rhs": {"expr": "0"}}]
    msg = " ".join(f.message for f in sync(t, tex()).of_kind("bad_entry"))
    assert "needs a derived check indexed by relation" in msg
    a["checks"].pop("derived")
    assert "needs a derived check indexed by relation" in " ".join(f.message for f in sync(t, tex()).of_kind("bad_entry"))
    a["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j]; pairs=close_family)"}, "rhs": {"expr": "0"}}]
    msg = " ".join(f.message for f in sync(t, tex()).of_kind("bad_entry"))
    assert "no derived check covers the relations ['mates']" in msg
    # a `pairs` key on the check, or a wider set, covers it
    a["checks"]["derived"][0]["pairs"] = "mates"
    assert not sync(t, tex()).of_kind("bad_entry")
    a["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j]; pairs=mates+close_family)"}, "rhs": {"expr": "0"}}]
    assert not sync(t, tex()).of_kind("bad_entry")
    with pytest.raises(CompileError):
        a["checks"]["derived"] = []
        compile_plan(t, tex(), **EVAL)


def test_malformed_partial_ends_are_bad_entries():
    t = translation()
    a = next(x for x in t.assumptions if x.get("box") == "Env-indep")
    a["partial_ends"] = [{"revoked_at": {"quote": "breaking \\assumptionid{Env-indep}"}},
                         {"replaced_by": "x", "pairs": ["mates"]},
                         {"revoked_at": {"quote": "breaking \\assumptionid{Env-indep}"}, "pairs": []},
                         {"revoked_at": {"quote": "never occurs in the document"}, "pairs": ["mates"]}]
    r = sync(t, tex())
    assert len(r.of_kind("bad_entry")) >= 3 and len(r.of_kind("stale_anchor")) == 1


def test_a_partial_end_before_the_start_stops_the_compile():
    t = translation()
    a = next(x for x in t.assumptions if x.get("box") == "Large-Ne")
    a["checks"]["derived"] = [{"lhs": {"expr": "corr(e[i], e[j]; pairs=mates)"}, "rhs": {"expr": "0"}}]
    a["partial_ends"] = [{"revoked_at": {"quote": "Additive phenotype\\n"}, "pairs": ["mates"]}] if False else \
        [{"revoked_at": {"section": "Causal form of phenotypes"}, "pairs": ["mates"]}]
    with pytest.raises(CompileError, match="partial end is at"):
        compile_plan(t, tex(), **EVAL)
