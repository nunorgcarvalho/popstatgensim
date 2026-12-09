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
    assert kinds == {"Additive-phenotype": "definition",    # any typed := defines (round 4)
                     "eq:additive-pheno-g": "definition",
                     "eq:additive-pheno-e": "definition",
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


# -- round 4: the psgw session's answers ------------------------------------------------------

def _doc(items, definitions=()):
    return {"schema_version": 2, "source": "t.tex", "labels": [],
            "categories": {"S-eq": {"family": "structural", "label": ""},
                           "P-meas": {"family": "parameter", "label": ""},
                           "R-mom": {"family": "result", "label": ""}},
            "items": items, "definitions": list(definitions), "terms": [], "revokes": [],
            "edges": [], "warnings": []}


PHENO_FUNCTION = {"id": "eq:pheno-function", "type": "display", "category": "S-eq",
                  "tex": r"y_i \;:=\; f_y(\Ginfo_i, \Einfo_i) - \E\big[f_y(\Ginfo_i, \Einfo_i)\big]"}
ADDITIVE = {"id": "Additive-phenotype", "type": "box", "category": "S-eq",
            "dependson": ["eq:pheno-function"], "tex": r"y_i \;:=\; g_i + e_i"}


def test_any_typed_definition_defines(loaded):
    _, reader, V = loaded
    R = Registry(V)
    assert premises_from_extractor(_doc([PHENO_FUNCTION]), reader, R) == []
    assert R.premises["eq:pheno-function"].kind == "definition"


def test_a_later_definition_linked_by_dependson_refines(loaded):
    _, reader, V = loaded
    R = Registry(V)
    assert premises_from_extractor(_doc([PHENO_FUNCTION, ADDITIVE]), reader, R) == []
    assert R.premises["Additive-phenotype"].kind == "definition"
    refined = R.premises["eq:pheno-function"]
    assert refined.kind == "structural" and "refined by Additive-phenotype" in refined.note
    assert len(refined.rules) == 1                  # still usable when cited


def test_unlinked_definitions_of_one_symbol_conflict(loaded):
    _, reader, V = loaded
    R = Registry(V)
    unlinked = dict(ADDITIVE, dependson=[])
    warnings = premises_from_extractor(_doc([PHENO_FUNCTION, unlinked]), reader, R)
    assert len(warnings) == 1 and "conflicting definitions of y" in warnings[0]
    assert R.premises["eq:pheno-function"].kind == "definition"


def test_refinement_through_a_cited_definition_checks(loaded):
    doc, reader, V = loaded
    mean = {"id": "phenotype-mean", "type": "inline", "category": "R-mom",
            "follows": "identity", "dependson": ["eq:pheno-function"], "tex": r"\E[y_i] = 0"}
    report = check_document(_doc([PHENO_FUNCTION, ADDITIVE, mean]), reader, V, probe=False)
    (r,) = next(i for i in report.items if i.id == "phenotype-mean").results
    assert r.status == "verified" and r.used == ("eq:pheno-function",)


def test_an_identity_with_a_definition_defines_and_checks(loaded):
    _, reader, V = loaded
    item = {"id": "eq:centered-genotype", "type": "display", "follows": "identity",
            "dependson": ["eq:centered-allele", "eq:genotype"],
            "tex": r"x_{ik} \;:=\; x_{ik}^{(m)} + x_{ik}^{(p)} \;=\; G_{ik} - 2 p_k",
            "lines": [{"tex": r"x_{ik} \;:=\; x_{ik}^{(m)} + x_{ik}^{(p)} \;=\; G_{ik} - 2 p_k",
                       "via": []}]}
    allele = {"id": "eq:centered-allele", "type": "display",
              "tex": r"x_{ik}^{(u)} \;:=\; G_{ik}^{(u)} - p_k"}
    genotype = {"id": "eq:genotype", "type": "display",
                "tex": r"G_{ik} \;:=\; G_{ik}^{(m)} + G_{ik}^{(p)}"}
    report = check_document(_doc([genotype, allele, item]), reader, V, probe=False)
    rep = next(i for i in report.items if i.id == "eq:centered-genotype")
    assert rep.premise.kind == "definition" and rep.status() == "verified"


SIGN = {"id": "sign-indicator", "symbol": r"\delta_k", "kind": "input-parameter",
        "domain": r"\{-1, 1\}", "symbols_yaml": ["delta"]}
EFFECTS_SIGN = {"id": "Effects-sign", "type": "box", "category": "P-meas", "over": "variants",
                "independent": [[r"\delta_k", r"\Binfo_k"]],
                "lines": [{"tex": r"\delta_k \perp \Binfo_k , \qquad \Pr(\delta_k = 1) \;=\; "
                                  r"\tfrac12 .", "via": []}]}


def test_a_probability_on_a_two_point_domain_gives_the_mean(loaded):
    _, reader, V = loaded
    R = Registry(V)
    assert premises_from_extractor(_doc([EFFECTS_SIGN], [SIGN]), reader, R) == []
    (rule,) = R.premises["Effects-sign"].rules
    from popstatgensim.checks.symbolic import VARIANTS
    assert rule.apply(E(V("delta", "l"), VARIANTS)) == 0
    assert len(R.premises["Effects-sign"].independences) == 1


def test_a_probability_needs_the_domain(loaded):
    _, reader, V = loaded
    R = Registry(V)
    warnings = premises_from_extractor(_doc([EFFECTS_SIGN]), reader, R)
    assert len(warnings) == 1 and "two-point domain" in warnings[0]


def test_restated_mean_zero_verifies_from_the_sign_box(loaded):
    _, reader, V = loaded
    effect = {"id": "eq:effect-size-function", "type": "display", "category": "S-eq",
              "tex": r"\beta_k \;:=\; \delta_k \sqrt{\fbeta(\Binfo_k)}"}
    restated = {"id": "Effects-first-moment-zero", "type": "box", "category": "R-mom",
                "follows": "identity", "over": "variants",
                "restates": ["Effects-sign", "eq:effect-size-function"],
                "lines": [{"tex": r"\E[\beta_k] \;=\; 0 .", "via": []}]}
    report = check_document(_doc([effect, EFFECTS_SIGN, restated], [SIGN]), reader, V,
                            probe=False)
    rep = next(i for i in report.items if i.id == "Effects-first-moment-zero")
    assert rep.status() == "verified"
    (rec,) = [r for r in results_file(report, "x")["results"]
              if r["id"] == "Effects-first-moment-zero"]
    assert rec["line"] == 0 and rec["restates"] == ["Effects-sign", "eq:effect-size-function"]


def test_an_inline_chain_has_a_null_line(loaded):
    _, reader, V = loaded
    genotype = {"id": "eq:genotype", "type": "display",
                "tex": r"G_{ik} \;:=\; G_{ik}^{(m)} + G_{ik}^{(p)}"}
    freq = {"id": "eq:allele-freq", "type": "display", "category": "S-eq",
            "tex": r"\E[G_{ik}^{(u)}] \;=\; p_k"}
    chain = {"id": "chain", "type": "inline", "category": "R-mom", "follows": "identity",
             "dependson": ["eq:allele-freq"], "tex": r"\E[G_{ik}] = 2 p_k = p_k + p_k"}
    report = check_document(_doc([genotype, freq, chain]), reader, V, probe=False)
    (rec,) = results_file(report, "x")["results"]
    assert rec["line"] is None and rec["status"] == "verified"


def test_perp_residual_equations_are_read(loaded):
    """A \\perp inside a superscript names the residual (glossary: segregation-residual,
    genotype-segregation-residual, genetic-value-residual); it is not an independence statement."""
    _, reader, _ = loaded
    tex = (r"x^{\perp(u)}_{ik} = \big(T^{(u)}_{ik} - \tfrac12\big)\big(x^{(m)}_{ik} - x^{(p)}_{ik}\big)"
           r" \;=\; \tfrac12 x_{ik}")
    sides, rels = reader(tex)
    assert rels == ["=", "="]
    assert all(v is not None for v, _ in sides), sides
    for src in (r"x^{\perp}_{ik}", r"g^{\perp}_{i}", r"g^\perp_i"):
        (value, problem), = reader(src)[0]
        assert value is not None and problem == ""
    (value, problem), = reader(r"g_i \perp e_i")[0]
    assert value is None and "independence statement" in problem


# -- parent index expressions: the transmission equations of Sections 1.4-1.6 -------------------

CENTERED_ALLELE = {"id": "eq:centered-allele", "type": "display",
                   "tex": r"x^{(u)}_{ik} \;:=\; G^{(u)}_{ik} - p_k"}
CENTERED_GENOTYPE = {"id": "eq:centered-genotype", "type": "display",
                     "tex": r"x_{ik} \;:=\; x^{(m)}_{ik} + x^{(p)}_{ik}"}
RESID = {"id": "eq:allele-transmit-resid", "type": "display",
         "tex": r"x^{(u)}_{ik} \;=\; \tfrac12 x_{u(i),k} + x^{\perp(u)}_{ik}",
         "lines": [{"tex": r"x^{(u)}_{ik} \;=\; \tfrac12 x_{u(i),k} + x^{\perp(u)}_{ik}",
                    "via": []}]}
RESID_DEF = {"id": "segregation-residual", "symbol": r"x^{\perp(u)}_{ik}",
             "def": r"The part not given by the parent, $x^{(u)}_{ik} = \tfrac12 x_{u(i),k} + "
                    r"x^{\perp(u)}_{ik}$.", "label": "eq:allele-transmit-resid",
             "symbols_yaml": ["x_perp_allele"]}
GENO_RESID_DEF = {"id": "genotype-segregation-residual", "symbol": r"x^{\perp}_{ik}",
                  "def": r"The sum, $x^{\perp}_{ik} := x^{\perp(m)}_{ik} + x^{\perp(p)}_{ik}$.",
                  "label": "eq:genotype-transmit", "symbols_yaml": ["x_perp"]}
_GT = [r"x_{ik} \;=\; x^{(m)}_{ik} + x^{(p)}_{ik}",
       r"\;=\; \tfrac12 x_{m(i),k} + x^{\perp(m)}_{ik} \;+\; \tfrac12 x_{p(i),k} + x^{\perp(p)}_{ik}",
       r"\;=\; \tfrac12 x_{m(i),k} + \tfrac12 x_{p(i),k} + x^{\perp}_{ik}"]
GENOTYPE_TRANSMIT = {"id": "eq:genotype-transmit", "type": "display", "follows": "identity",
                     "tex": _GT, "lines": [{"tex": _GT[0], "via": ["eq:centered-genotype"]},
                                           {"tex": _GT[1], "via": ["eq:allele-transmit-resid"]},
                                           {"tex": _GT[2], "via": []}]}


def test_parent_indexed_transmission_equations_verify(loaded):
    """x_{m(i),k} is the mother's genotype; the residuals' definitions come from their
    \\definition blocks (a := in the def text, or the labeled display solved for the symbol)."""
    _, reader, V = loaded
    doc = _doc([CENTERED_ALLELE, CENTERED_GENOTYPE, RESID, GENOTYPE_TRANSMIT],
               [RESID_DEF, GENO_RESID_DEF])
    R = Registry(V)
    assert premises_from_extractor(doc, reader, R) == []
    assert R.premises["segregation-residual"].kind == "definition"
    assert R.canonical(["eq:allele-transmit-resid"]) == {"segregation-residual"}
    report = check_document(doc, reader, V, probe=False)
    rep = next(i for i in report.items if i.id == "eq:genotype-transmit")
    assert rep.status() == "verified", rep.text()
    # the identity's result rule expresses x_ik through the parents once, without looping
    (rule,) = rep.premise.rules
    assert rule.apply(V("x", "m(i)", "k")) is None


def test_a_def_texts_equation_is_not_solved_without_a_label(loaded):
    _, reader, V = loaded
    freq = {"id": "allele-frequency", "symbol": "p_k",
            "def": r"The expected allele, $\E[G^{(u)}_{ik}] = p_k$."}
    R = Registry(V)
    assert premises_from_extractor(_doc([], [freq]), reader, R) == []
    assert "allele-frequency" not in R


GAMETE = {"id": "Gamete-formation", "type": "box", "category": "S-eq",
          "tex": r"\breve{G}^{(h)}_{u(i),k} \;:=\; \big(1 - \Delta^{(h)}_{u(i),k}\big)\, "
                 r"G^{(h)}_{u(i),k} \;+\; \Delta^{(h)}_{u(i),k}\, \big(1 - G^{(h)}_{u(i),k}\big) , "
                 r"\qquad \breve{x}^{(h)}_{u(i),k} \;:=\; \breve{G}^{(h)}_{u(i),k} - p_k"}
SEGREGATION = {"id": "Segregation", "type": "box", "category": "S-eq",
               "dependson": ["eq:centered-allele", "Gamete-formation"],
               "tex": r"x^{(u)}_{ik} \;:=\; T^{(u)}_{ik}\, \breve{x}^{(m)}_{u(i),k} \;+\; "
                      r"\big(1 - T^{(u)}_{ik}\big)\, \breve{x}^{(p)}_{u(i),k}"}
TRANSMIT_T = {"id": "eq:allele-transmit-T", "type": "display", "follows": "identity",
              "dependson": ["Segregation", "No-mutation", "eq:allele-transmit-resid"],
              "tex": r"x^{\perp(u)}_{ik} \;=\; \big(T^{(u)}_{ik} - \tfrac12\big)"
                     r"\big(x^{(m)}_{u(i),k} - x^{(p)}_{u(i),k}\big)"}


@pytest.mark.parametrize("no_mutation, status", [
    (r"\nu = 0 , \qquad \Delta^{(h)}_{u(i),k} = 0", "verified"),
    (r"\nu = 0", "failed"),         # nu = 0 alone does not set the indicators to 0
])
def test_segregation_through_gamete_copies(loaded, no_mutation, status):
    _, reader, V = loaded
    box = {"id": "No-mutation", "type": "box", "category": "P-in", "tex": no_mutation}
    doc = _doc([CENTERED_ALLELE, CENTERED_GENOTYPE, RESID, GAMETE, box, SEGREGATION,
                TRANSMIT_T], [RESID_DEF])
    doc["categories"]["P-in"] = {"family": "parameter", "label": ""}
    report = check_document(doc, reader, V, probe=False)
    seg = next(i for i in report.items if i.id == "Segregation")
    # an allele through its parent's gamete copies holds where the parents are in the
    # pedigree: used when cited, and eq:centered-allele stays the implicit definition
    assert seg.premise.kind == "structural"
    R = Registry(V)
    premises_from_extractor(doc, reader, R)
    assert R.premises["eq:centered-allele"].kind == "definition"
    rep = next(i for i in report.items if i.id == "eq:allele-transmit-T")
    assert rep.status() == status, rep.text()


def test_section_1_5_symbols_are_read(loaded):
    """Genotypic similarity and IBS symbols (glossary: genotypic-similarity, grm, ...)."""
    _, reader, V = loaded
    for src, name in [(r"A_{ij}", "A"), (r"\widehat{A}_{ij}", "A_hat"), (r"\bA", "GRM"),
                      (r"M_T", "M_T"), (r"\overline{\IBS}_{ij}", "IBS_bar")]:
        assert V.family_of(reader.expression(src)).name == name
    grm = {"id": "eq:grm", "type": "display",
           "tex": r"A_{ij} \;:=\; \frac{1}{M} \sum_{k=1}^{M} \tilde{x}_{ik} \tilde{x}_{jk}"}
    std = {"id": "eq:standardized", "type": "display",
           "tex": r"\tilde{x}_{ik} \;:=\; \frac{x_{ik}}{\sqrt{2 p_k q_k}}"}
    claim = {"id": "grm-unstandardized", "type": "inline", "category": "R-mom",
             "follows": "identity", "dependson": ["eq:grm", "eq:standardized"],
             "tex": r"A_{ij} = \frac{1}{M} \sum_{k=1}^{M} \frac{x_{ik} x_{jk}}{2 p_k q_k}"}
    report = check_document(_doc([grm, std, claim]), reader, V, probe=False)
    rep = next(i for i in report.items if i.id == "grm-unstandardized")
    assert rep.status() == "verified", rep.text()
