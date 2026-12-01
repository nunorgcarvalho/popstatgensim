"""The acceptance run of the plan compiler on the user's real document (psgw commit f0d1518,
read through helpers/psgw_doc.py and skipped when it is not available) with the fixture
translation of its 34 boxes: all boxes found, in the inventory's order, the in-force timeline of
the inventory, and the compiled plan. The behavior of the sync findings and the compiler is
tested on a small synthetic document in test_compile.py."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from helpers.psgw_doc import real_tex_text

from popstatgensim.checks.core import expr as ex
from popstatgensim.checks.core.compile import Translation, compile_plan, sync
from popstatgensim.checks.core.plan import Plan
from popstatgensim.checks.core.texdoc import TexDoc

pytest.importorskip("yaml")
from popstatgensim.checks.translation import evaluators, load_translation  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
TRANSLATION = FIXTURES / "translation"
TIMELINE = json.loads((FIXTURES / "psgw_v2_timeline.json").read_text())
BASE_T = load_translation(TRANSLATION)
EVAL = evaluators()


@pytest.fixture(scope="module")
def tex_text():
    return real_tex_text()


@pytest.fixture(autouse=True)
def _real_document(tex_text):
    global TEX_TEXT
    TEX_TEXT = tex_text


@pytest.fixture(scope="module")
def plan_dict(tex_text):
    return compile_plan(copy.deepcopy(BASE_T), TexDoc.from_text(tex_text), commit="f0d1518", **EVAL)


def translation() -> Translation:
    return copy.deepcopy(BASE_T)


def tex(old: str | None = None, new: str = "") -> TexDoc:
    """The real document (the test is skipped when it is not available)."""
    return TexDoc.from_text(TEX_TEXT)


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
    syms = {s["id"]: s for s in plan_dict["symbols"]}
    assert len(syms) == len(plan_dict["symbols"])               # one entry per id
    assert syms["M"]["size_of"] == "site" and syms["M"]["tex"] == ["M"]
    va = syms["V_A"]
    assert va["bindings"] == {"psgs": "var(g)", "pathmgr": {"symbol": "V_A", "generation": "t"}}
    assert "\\VAt" in va["tex"] and len(va["tex"]) == 2           # both templates of the id
    assert syms["rho_y"]["bindings"]["spec"].startswith("population.schedule")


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
