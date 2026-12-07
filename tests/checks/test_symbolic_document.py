"""checks.symbolic, round 3: the real extractor JSON (schema 1 and 2), the document report,
the results file a reader joins on, and the command line.

The fixture ``fixtures/psgw_items_v2.json`` has the extractor's shape (schema 2) for Sections
1.1 to 1.2.1 of relative_covariance.tex, with the document's LaTeX, plus a few identities
(``genotype-mean``, ``allele-var``, ``eq:genetic-value``) and one deliberately wrong one
(``wrong-var``).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("yaml")

from popstatgensim.checks.core.latex import MacroTable
from popstatgensim.checks.symbolic import E, INDIVIDUALS, Registry
from popstatgensim.checks.symbolic import relative_covariance as rc
from popstatgensim.checks.symbolic.adapter import (AdapterError, LatexReader, equations_of,
                                                   items_from_extractor, premises_from_extractor,
                                                   read_extracted, symbol_table)
from popstatgensim.checks.symbolic.document import (RESULTS_SCHEMA, check_document, find_macros,
                                                    load_document, main, results_file)

FIXTURES = Path(__file__).parent / "fixtures"
ITEMS = FIXTURES / "psgw_items_v2.json"
MACROS = FIXTURES / "psgw_macros.sty"


@pytest.fixture(scope="module")
def raw():
    return json.loads(ITEMS.read_text())


@pytest.fixture(scope="module")
def loaded():
    return load_document(ITEMS, MACROS)


@pytest.fixture(scope="module")
def built(loaded):
    doc, reader, vocab = loaded
    R = Registry(vocab)
    return R, premises_from_extractor(doc, reader, R)


@pytest.fixture(scope="module")
def report(loaded):
    doc, reader, vocab = loaded
    return check_document(doc, reader, vocab, probe=False)


# -- reading the JSON ------------------------------------------------------------------------

def test_schema_2_categories_give_families(raw):
    doc = read_extracted(raw)
    assert doc.schema_version == 2 and doc.categories["P-meas"] == "parameter"
    assert doc.kind_of_category("P-meas") == "assumption"
    assert doc.kind_of_category("R-mom") == "result"


def test_schema_1_categories_are_read_too(raw):
    v1 = copy.deepcopy(raw)
    v1["schema_version"] = 1
    v1["categories"] = {k: v["family"] for k, v in raw["categories"].items()}
    assert read_extracted(v1).categories == read_extracted(raw).categories


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(schema_version=3), "schema_version 3"),
    (lambda d: d.pop("definitions"), "lacks definitions"),
    (lambda d: d["items"].append({"id": "z", "type": "figure"}), "item types"),
])
def test_unknown_shapes_are_refused(raw, change, message):
    data = copy.deepcopy(raw)
    change(data)
    with pytest.raises(AdapterError, match=message):
        read_extracted(data)


def test_typed_items_are_the_ones_with_claim_keys(raw):
    typed = {i["id"] for i in read_extracted(raw).typed}
    assert {"Biallelic", "genotype-mean", "Env-indep"} <= typed
    assert not typed & {"eq:genotype", "eq:allele-freq", "eq:additive-pheno"}


# -- LaTeX conventions of the real document ---------------------------------------------------

def test_side_by_side_equations_are_split():
    tex = (r"\tilde{x}_{ik}^{(u)} \;:=\; \frac{x_{ik}^{(u)}}{\sqrt{2 p_k q_k}} , \qquad "
           r"\tilde{x}_{ik} \;:=\; \frac{x_{ik}}{\sqrt{2 p_k q_k}}")
    first, second = equations_of(tex)
    assert first.endswith(r"{\sqrt{2 p_k q_k}}") and second.startswith(r"\tilde{x}_{ik} ")


def test_a_qualifier_stays_with_its_equation():
    (eq,) = equations_of(r"p_k \;:=\; \E[G_{ik}^{(u)}] \qquad \text{for } u \in \{m, p\}")
    assert r"\text{for }" in eq


def test_bare_form_reads_at_generic_indices(loaded):
    _, reader, V = loaded
    assert reader.expression(r"\E[g]") == E(V("g", "i"), INDIVIDUALS)


def test_bare_forms_come_only_from_definitions():
    V = rc.vocabulary()
    macros = MacroTable.from_sty(MACROS.read_text())
    reader = LatexReader(symbol_table(V, macros), V)
    with pytest.raises(AdapterError):
        reader.expression(r"\E[g]")


def test_reader_survives_unsupported_environments(loaded):
    _, reader, _ = loaded
    sides, relations = reader(r"x = \begin{cases} 1 & a \\ 0 & b \end{cases}")
    assert sides[0][0] is None and "cases" in sides[0][1] and relations == []


# -- premises from the real shape -------------------------------------------------------------

def test_premise_kinds(built):
    R, _ = built
    kinds = {k: R.premises[k].kind for k in ("Additive-phenotype", "eq:additive-pheno-g",
                                             "eq:additive-pheno-e", "GE-indep-within",
                                             "Biallelic", "eq:genotype", "q-def",
                                             "genotype-mean")}
    assert kinds == {"Additive-phenotype": "structural",
                     "eq:additive-pheno-g": "definition",   # a \definition's label
                     "eq:additive-pheno-e": "structural",   # typed, no \definition points at it
                     "GE-indep-within": "assumption", "Biallelic": "structural",
                     "eq:genotype": "definition", "q-def": "definition",
                     "genotype-mean": "result"}


def test_a_box_statement_is_read_through_the_box(built):
    R, warnings = built
    assert "eq:additive-pheno-y" not in R.premises
    assert R.canonical(["eq:additive-pheno-y"]) == {"Additive-phenotype"}
    assert not any("already registered" in w for w in warnings)


def test_a_definition_by_a_moment_names_the_moment(built, loaded):
    R, _ = built
    V = loaded[2]
    (rule,) = R.premises["eq:allele-freq"].rules
    assert rule.apply(E(V("G_allele", "m", "j", "l"), INDIVIDUALS)) == V("p", "l")


def test_side_by_side_definitions_both_register(built):
    R, _ = built
    assert len(R.premises["eq:standardized"].rules) == 2


def test_independence_lists(built):
    R, warnings = built
    (ind,) = R.premises["GE-indep-within"].independences
    assert set(ind.groups) == {frozenset({"g"}), frozenset({"e"})}
    assert "Env-indep" not in R.premises
    assert any(w.startswith("Env-indep: independence between values of one family")
               for w in warnings)


def test_untyped_equations_without_definitions_give_nothing(built):
    R, _ = built
    assert "eq:var-x" not in R.premises


def test_definition_domains(built):
    R, _ = built
    (dom,) = R.premises["genotype"].domains
    assert dom.family == "G" and dom.values == (0, 1, 2)


# -- the document report ----------------------------------------------------------------------

def test_report_verdicts(report):
    status = {r.id: r.status() for r in report.items}
    assert status["genotype-mean"] == status["allele-var"] == "verified"
    assert status["eq:genetic-value"] == "verified"
    assert status["wrong-var"] == "failed"
    assert status["Env-indep"] == "unread" and status["Biallelic"] == "premise"
    assert report.failed


def test_report_warns_over_citation(report):
    by_id = {r.id: r for r in report.items}
    (gm,) = by_id["genotype-mean"].results
    assert gm.warnings == ("cited but not needed: Biallelic",)
    (gv,) = by_id["eq:genetic-value"].results
    assert gv.warnings == ("line 2: cited but not needed: Biallelic",)


def test_exact_form_of_an_approximate_claim(report):
    item = next(r for r in report.items if r.id == "genetic-value-mean")
    assert not item.results and [r.status for r in item.exact] == ["verified"]


def test_report_text_and_json(report):
    text = report.text()
    assert "[failed] wrong-var" in text and "Untyped items" in text
    json.dumps(report.to_dict(), default=str)


# -- the results file ---------------------------------------------------------------------------

def test_results_file_shape(report):
    out = results_file(report, "sha256:abc")
    assert out["schema"] == RESULTS_SCHEMA and out["source_digest"] == "sha256:abc"
    keys = {"id", "line", "status", "reason", "residual_tex", "unresolved_tex", "used",
            "unused", "missing", "restates"}
    assert all(keys <= set(r) for r in out["results"])
    json.loads(json.dumps(out))         # plain JSON: no psgs objects


def test_results_file_records(report):
    recs = {(r["id"], r["line"]): r for r in results_file(report, "x")["results"]}
    assert set(recs) == {("genotype-mean", None), ("allele-var", None), ("wrong-var", None),
                         ("eq:genetic-value", 0), ("eq:genetic-value", 1),
                         ("eq:genetic-value", 2)}
    wrong = recs[("wrong-var", None)]
    assert wrong["status"] == "failed" and wrong["residual_tex"] == "p_{k}^{2} - p_{k}"
    assert recs[("genotype-mean", None)]["unused"] == ["Biallelic"]
    assert recs[("eq:genetic-value", 1)]["unused"] == ["Biallelic"]
    assert recs[("eq:genetic-value", 0)]["used"] == ["eq:additive-pheno-g", "Additivity",
                                                     "Linearity", "genotype-mean"]


# -- the command line ---------------------------------------------------------------------------

def test_cli_writes_the_results_file(tmp_path, capsys):
    results, full = tmp_path / "results.json", tmp_path / "report.json"
    code = main([str(ITEMS), "--macros", str(MACROS), "--results", str(results),
                 "--json", str(full), "--no-probe"])
    assert code == 1                                    # wrong-var fails
    assert "[verified] genotype-mean" in capsys.readouterr().out
    out = json.loads(results.read_text())
    assert out["schema"] == RESULTS_SCHEMA and out["source_digest"].startswith("sha256:")
    assert json.loads(full.read_text())["counts"]["failed"] == 1


def test_find_macros_walks_up_from_the_source(tmp_path):
    (tmp_path / "tex").mkdir()
    (tmp_path / "tex" / "macros.sty").write_text(MACROS.read_text())
    doc_dir = tmp_path / "writeups" / "doc"
    doc_dir.mkdir(parents=True)
    (doc_dir / "doc.tex").write_text("")
    js = doc_dir / "items.json"
    js.write_text("{}")
    assert find_macros(js, "doc.tex") == tmp_path / "tex" / "macros.sty"
