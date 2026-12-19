"""The verification report (design section 8): document order, the summary lists at the top,
byte-identical output for the same inputs, and tolerance of records this version does not know."""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path

import pytest

from popstatgensim import cli
from popstatgensim.checks.report import build_report, load_records, parse_macros, write_report
from popstatgensim.checks.report.figures import figure_svg

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def slice_run(tmp_path_factory):
    pytest.importorskip("yaml")
    from popstatgensim.checks.translation import compile_directory

    out = tmp_path_factory.mktemp("slice_report")
    plan = compile_directory(FIXTURES / "slice" / "translation", None, "test")
    (out / "plan.json").write_text(json.dumps(plan))
    cli.main(["check", "run", str(out / "plan.json"), "--scale", "toy", "--out", str(out / "run")])
    return out, plan, out / "run" / "results.jsonl"


def records_of(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def pos(text, needle):
    i = text.find(needle)
    assert i >= 0, needle
    return i


def rec(sid, kind="assumption", check="structural", method="spec", verdict="holds", scenario="rm", **kw):
    return {"schema": "psgs.check_result/1", "subject": {"type": kind, "id": sid}, "check": check,
            "method": method, "verdict": verdict, "scenario": scenario, **kw}


# -- the slice, end to end --------------------------------------------------------------------

def test_the_slice_report_is_written_in_document_order(slice_run):
    out, plan, results = slice_run
    code = cli.main(["check", "report", str(out / "plan.json"), str(results), "-o", str(out / "report")])
    assert code == 0
    html = (out / "report" / "index.html").read_text()
    # sections and items follow the .tex
    assert pos(html, "1 Random mating</h2>") < pos(html, "2 Assortative mating</h2>")
    order = ["item-Random-mating", "item-Large-Ne", "item-Random-mates-unrelated", "item-Primary-AM", "item-eq-rhog-t"]
    positions = [pos(html, f'id="{a}"') for a in order]
    assert positions == sorted(positions)
    assert pos(html, "The document") > pos(html, "Needs attention")          # the top comes first
    # the equation is the document's LaTeX, left for KaTeX; the library is pinned
    assert r"\[\rho_g^{(t)} \;=\; \rho_y \, \frac{V_A^{(t)}}{V_Y^{(t)}}\]" in html
    assert "KaTeX/0.16.9/katex.min.js" in html and "integrity=" in html
    assert 'name="viewport"' in html and "prefers-color-scheme:dark" in html
    # figures are inline SVG; the sweep marks its tripping point
    assert html.count("<svg") >= 2 and 'class="trip"' in html
    # nothing is fetched except KaTeX
    assert set(re.findall(r'(?:src|href)="(https?://[^/"]+)', html)) == {"https://cdnjs.cloudflare.com"}
    merged = json.loads((out / "report" / "results.json").read_text())
    assert len(merged["results"]) == 7 and merged["summary"]["counts"]["total"] == 7
    md = (out / "report" / "report.md").read_text()
    assert "5e809c2eea9ea2f9ffc4bb20fb0a1231866f9f9af9a070b17ad390b33b3d1d96" in md      # the .tex digest


def test_the_top_lists_the_inconclusive_claim_with_its_replicates(slice_run):
    out, plan, results = slice_run
    files = build_report(plan, load_records([results])[0])
    md = files["report.md"]
    assert "## Inconclusive (1)" in md
    line = next(x for x in md.splitlines() if x.startswith("- `eq:rhog-t`"))
    # seed-specific (fixtures use project seeds 9 and 10, 8 replicates; the Student quantile on 7 df
    # is about 5.5): the largest of the rows' needs, the one nearest its band edge; a regression
    # value of the machinery, not a statement about the claim. 8629 -> 9609 when p0 became the
    # founder model's latent frequency (decision D-0099): effect sizes and centering moved
    # 9609 -> 2916 when causal sites were restricted to sites polymorphic in the founders (D-0102; the
    # toy fixtures have few founders, so some sites are fixed): a different causal set, same machinery.
    # 257949 -> 2916 when the component spec gained the annotation fields (the study digest keys the seeds)
    # 2916 -> 1887 when Mating gained its revision field (2: assortment index standardized within
    # each sex), which changes both the seeds and the assortative populations
    assert "needs 1887 replicates (have 8)" in line
    assert "- scale: toy" in md and "popstatgensim" in md and "rho_y: measured" in md
    assert "seeds:" in md
    html = files["index.html"]
    assert 'class="need"' in html and "needs 1887 replicates" in html


def test_the_report_shows_the_interval_quantile_and_the_within_run_se(slice_run):
    out, plan, results = slice_run
    html = build_report(plan, load_records([results])[0])["index.html"]
    assert "interval quantile" in html and "Student, 7 df" in html
    assert "se within" in html                                   # a table column beside the SE


# -- the summary lists --------------------------------------------------------------------------

def test_named_lists_at_the_top(slice_run):
    _, plan, _ = slice_run
    records = [
        rec("eq:rhog-t", "claim", "derived", "simulation", "violated", "am_from_rm", diagnosis="discrepancy"),
        rec("Random-mating", verdict="violated", scenario="rm", flags=["unexpected_violation"]),
        rec("Large-Ne", check="derived", method="simulation", verdict="holds", scenario="rm",
            flags=["structural_measured_conflict"]),
        rec("Primary-AM", check="derived", method="simulation", verdict="inconclusive", scenario="am_from_rm",
            replicates=3, replicates_needed=40),
    ]
    files = build_report(plan, records)
    md = files["report.md"]
    section = lambda title: md.split(f"## {title}")[1].split("\n## ")[0]
    assert "`eq:rhog-t`" in section("Discrepancies (1)")
    assert "`Random-mating`" in section("Unexpected violations (1)")
    assert "`Large-Ne`" in section("Structural verdict and measurement disagree (1)")
    assert "needs 40 replicates (have 3)" in section("Inconclusive (1)")
    html = files["index.html"]
    assert pos(html, "Discrepancies") < pos(html, "Unexpected violations") < pos(html, "Inconclusive")
    summary = json.loads(files["results.json"])["summary"]["attention"]
    assert [x["id"] for x in summary["discrepancy"]] == ["eq:rhog-t"]


def test_claim_card_shows_methods_side_by_side_with_status_chips(slice_run):
    _, plan, _ = slice_run
    records = [
        rec("Primary-AM", scenario="am_from_rm"),
        rec("Large-Ne", check="derived", method="simulation", verdict="violated", scenario="am_from_rm"),
        rec("eq:rhog-t", "claim", "derived", "simulation", "holds", "am_from_rm",
            in_force=["Large-Ne", "Primary-AM"], rests_on={"Primary-AM": "holds"}, diagnosis="confirmed"),
        rec("eq:rhog-t", "claim", "derived", "symbolic", "holds", "am_from_rm"),
    ]
    html = build_report(plan, records)["index.html"]
    card = html[html.index('id="item-eq-rhog-t"'):]
    assert 'class="methods n2"' in card and card.index(">simulation<") < card.index(">symbolic<")
    assert re.search(r'class="chip c-violated"[^>]*><a href="#item-Large-Ne"', card)
    assert re.search(r'class="chip c-holds rests"[^>]*><a href="#item-Primary-AM"', card)


# -- determinism ------------------------------------------------------------------------------

def test_same_inputs_give_identical_bytes_in_any_order(slice_run, tmp_path):
    out, plan, results = slice_run
    recs = records_of(results)
    shuffled = copy.deepcopy(recs) + copy.deepcopy(recs[:2])               # reordered, with duplicates
    random.Random(1).shuffle(shuffled)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    b.write_text("\n".join(json.dumps(r) for r in shuffled) + "\n")
    write_report(plan, [a], tmp_path / "r1")
    write_report(plan, [b], tmp_path / "r2")
    write_report(plan, [a], tmp_path / "r3")
    for name in ("index.html", "report.md", "results.json"):
        assert (tmp_path / "r1" / name).read_bytes() == (tmp_path / "r2" / name).read_bytes()
        assert (tmp_path / "r1" / name).read_bytes() == (tmp_path / "r3" / name).read_bytes()


# -- other tools' records, and fields nobody planned for ---------------------------------------

def test_unknown_fields_kinds_and_subjects_do_not_break_rendering(slice_run, tmp_path):
    out, plan, results = slice_run
    extra = [
        rec("eq:rhog-t", "claim", "derived", "symbolic", "holds", "am_from_rm", future_field={"a": [1, 2]},
            figure={"kind": "hologram", "data": {"x": 1}}, band="nan", lhs="inf", z=None,
            provenance={"tool": "pathMgr 0.1", "check": "closed form"}),
        rec("eq:rhog-t", "claim", "derived", "pedigree", "a-new-verdict", "am_from_rm",
            diagnosis="a-new-diagnosis", figure={"kind": "series", "data": {"labels": [0, 1], "deviation": [0.1, "nan"]}},
            table=[{"label": 0, "novel_column": {"k": 1}, "verdict": "holds"}]),
        rec("Not-in-the-plan", "claim", "derived", "symbolic", "holds", "elsewhere", rests_on={"Ghost": "holds"}),
        rec("Large-Ne", "assumption", "sensitivity", "simulation", "holds", "rm", sweep={"targets": ["bad", 3]},
            figure={"kind": "sweep", "data": {"targets": [{"points": [{"x": "a"}]}]}}),
    ]
    other = [{"schema": "psgs.measurement/1", "id": "m", "value": 1}, {"schema": "psgs.check_result/9", "subject": 3}]
    f = tmp_path / "mixed.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [*records_of(results), *extra, *other]) + "\n")
    info = write_report(plan, [f], tmp_path / "out")
    assert info["skipped"] == {"other_schema": 1, "unreadable": 1}
    html = (tmp_path / "out" / "index.html").read_text()
    assert "Results not in the plan" in html and "Not-in-the-plan" in html and "pathMgr 0.1" in html
    assert "a-new-verdict" in html and "hologram" not in html
    assert len(json.loads((tmp_path / "out" / "results.json").read_text())["results"]) == 7 + len(extra)
    assert "future_field" in (tmp_path / "out" / "results.json").read_text()      # kept as received


def test_pathmgr_style_records_load_from_a_directory_and_a_json_array(slice_run, tmp_path):
    out, plan, results = slice_run
    d = tmp_path / "res"
    d.mkdir()
    (d / "b.json").write_text(json.dumps([rec("eq:rhog-t", "claim", "derived", "symbolic", "holds", "am_from_rm")]))
    (d / "a.jsonl").write_text(Path(results).read_text())
    recs, skipped = load_records([d])
    assert len(recs) == 8 and skipped == {"other_schema": 0, "unreadable": 0}


def test_an_empty_record_set_still_renders(slice_run):
    files = build_report(slice_run[1], [])
    assert "no results for this item" in files["index.html"] and "## Results" in files["report.md"]


# -- macros and figures ------------------------------------------------------------------------

def test_macros_are_read_from_sty_source():
    src = (r"\newcommand{\VAt}{V_A^{(t)}} % comment" "\n" r"\newcommand{\pair}[2]{(#1, #2)}" "\n"
           r"\DeclareMathOperator*{\argmin}{arg\,min}" "\n" r"\newcommand{\Mu}{\overleftrightarrow{\mathcal{M}}}")
    m = parse_macros(src)
    assert m["\\VAt"] == "V_A^{(t)}" and m["\\pair"] == "(#1, #2)"
    assert m["\\argmin"] == r"\operatorname*{arg\,min}" and m["\\Mu"] == r"\overleftrightarrow{\mathcal{M}}"


def test_macros_reach_the_page(slice_run, tmp_path):
    sty = tmp_path / "macros.sty"
    sty.write_text(r"\newcommand{\VAt}{V_A^{(t)}}")
    out, plan, results = slice_run
    write_report(plan, [results], tmp_path / "o", [sty])
    assert '"\\\\VAt": "V_A^{(t)}"' in (tmp_path / "o" / "index.html").read_text()


def test_figures_are_drawn_or_skipped():
    band = {"kind": "series", "data": {"labels": [0, 1], "deviation": [0.1, -0.2], "se": [0.05, 0.05],
                                       "band": [0.1, 0.1], "confidence_z": 3, "verdict": ["holds", "violated"]}}
    assert figure_svg(band).count("<circle") == 2 and "v-violated" in figure_svg(band)
    assert figure_svg({"kind": "unknown", "data": {}}) == "" and figure_svg(None) == ""


def test_tick_labels_are_cut_before_escaping():
    # a multi-part label is a list; its quotes used to be escaped to `&#x27;` and then cut mid-entity
    data = {"labels": [["mates", 0], ["it's a long label", "x"], "plain"], "deviation": [0.1, -0.2, 0.0],
            "se": [0.05, 0.05, 0.05], "band": [0.1, 0.1, 0.1], "confidence_z": 3,
            "verdict": ["holds", "violated", "holds"]}
    svg = figure_svg({"kind": "forest", "data": data})
    ticks = re.findall(r'<text class="tk"[^>]*text-anchor="middle">(.*?)</text>', svg)
    assert len(ticks) == 3
    shown = [re.sub(r"<title>.*?</title>", "", t) for t in ticks]
    assert shown[0] == "mates, 0" and shown[2] == "plain"
    assert shown[1] == "it&#x27;s a lo…"                         # ten characters, the last an ellipsis
    assert "&#<" not in svg and "&#x2<" not in svg and "['" not in svg  # no half-cut entity or list repr
    assert "<title>it&#x27;s a long label, x</title>" in ticks[1]      # the full label is the tooltip


def test_the_report_names_scenarios_by_title_with_the_id_beside(slice_run, tmp_path):
    out, plan, results = slice_run
    p = json.loads(json.dumps(plan))
    p["scenarios"]["rm"]["title"] = "Random mating"
    for it in p["items"]:
        if it.get("label") == "Large-Ne":
            it["checks"]["sensitivity"]["title"] = "Founder count"
    (tmp_path / "plan.json").write_text(json.dumps(p))
    assert cli.main(["check", "report", str(tmp_path / "plan.json"), str(results), "-o", str(tmp_path / "r")]) == 0
    html = (tmp_path / "r" / "index.html").read_text()
    assert '<strong class="stitle">Random mating</strong> <code>rm</code>' in html
    assert "<code>am_from_rm</code>" in html and 'class="stitle">Assortative' not in html   # untitled: the id alone
    assert "sweep: <strong>Founder count</strong>" in html
    md = (tmp_path / "r" / "report.md").read_text()
    assert "| Random mating (rm) |" in md and "| am_from_rm |" in md
