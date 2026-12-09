"""checks.symbolic: Sections 1.5 and 1.6 of relative_covariance.tex (IBS, IBD, kinship,
inbreeding).

Covers piecewise {0,1} functions read from a ``cases`` environment and reduced to their
polynomial through the arguments' domain, whole-set sums over origins
(``\\sum_{u,v \\in \\{m,p\\}}``), the symmetric indicator functions ``\\IBS`` and ``\\IBD``, the
relatedness symbols, an identity that also defines its symbol (its result comes with it when
cited), a qualified equation (``\\qquad (i \\neq j)``) not encoded as a rule, a box whose claim's
tex key states more than its display, and a definition that cites the item stating its domain.
"""

from __future__ import annotations

from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("yaml")

from popstatgensim.checks.core import expr as X
from popstatgensim.checks.core.latex import LatexError, parse_latex
from popstatgensim.checks.symbolic import Registry
from popstatgensim.checks.symbolic.adapter import premises_from_extractor, symbol_table
from popstatgensim.checks.symbolic.document import check_document, load_document
from popstatgensim.checks.symbolic.normal import Normalizer, simplify_residual

FIXTURES = Path(__file__).parent / "fixtures"
ITEMS = FIXTURES / "psgw_items_v2.json"
MACROS = FIXTURES / "psgw_macros.sty"


@pytest.fixture(scope="module")
def loaded():
    return load_document(ITEMS, MACROS)


def _doc(items, definitions=()):
    cats = {"S-eq": "structural", "S-dom": "structural", "P-reg": "parameter",
            "P-in": "parameter", "R-alg": "result", "R-mom": "result", "C": "other"}
    return {"schema_version": 2, "source": "t.tex", "labels": [],
            "categories": {c: {"family": f, "label": ""} for c, f in cats.items()},
            "items": items, "definitions": list(definitions), "terms": [], "revokes": [],
            "edges": [], "warnings": []}


def _status(report, iid):
    rep = next(i for i in report.items if i.id == iid)
    return rep.status(), rep


BIALLELIC = {"id": "Biallelic", "type": "box", "category": "S-dom",
             "domain": r"G^{(u)}_{ik} \in \{0,1\}"}
ALLELE_COUNT = {"id": "allele-count", "symbol": r"G^{(u)}_{ik}", "dependson": ["Biallelic"],
                "symbols_yaml": ["G_allele"]}
IBS_LINES = [
    r"\IBS\big(G^{(u)}_{ik}, G^{(v)}_{jk}\big) \;:=\; \begin{cases} 1 & G^{(u)}_{ik} = "
    r"G^{(v)}_{jk} \\ 0 & G^{(u)}_{ik} \neq G^{(v)}_{jk} \end{cases}",
    r"\;=\; 1 - \big(G^{(u)}_{ik} - G^{(v)}_{jk}\big)^2",
]


def _ibs(via):
    return {"id": "eq:ibs", "type": "display", "category": "R-alg", "follows": "identity",
            "tex": IBS_LINES, "lines": [{"tex": IBS_LINES[0], "via": []},
                                        {"tex": IBS_LINES[1], "via": via}]}


IBS_DEF = {"id": "ibs", "symbol": r"\IBS\big(G^{(u)}_{ik}, G^{(v)}_{jk}\big)",
           "domain": r"\{0,1\}", "label": "eq:ibs"}


# -- reading -------------------------------------------------------------------------------------

def test_relatedness_symbols_are_read(loaded):
    _, reader, V = loaded
    for src, name in [(r"\Theta_{ij}", "Theta"), (r"\Theta^{(uv)}_{ijk}", "Theta_uv"),
                      (r"\Theta^{(mp)}_{iik}", "Theta_uv"), (r"\pi_{ij}", "pi"),
                      (r"f_i", "f"), (r"f_{ik}", "f_site"), (r"N_e", "N_e"), (r"t_F", "t_F"),
                      (r"G^{(v)}_{jk}", "G_allele"),
                      (r"\IBD\big(G^{(u)}_{ik}, G^{(v)}_{jk}\big)", "IBD"),
                      (r"\IBS(G^{(u)}_{ik}, G^{(v)}_{jk})", "IBS")]:
        assert V.family_of(reader.expression(src)).name == name, src
    # f_g(...) is still the function, not f_i at i = g
    assert V.family_of(reader.expression(r"f_g(\Ginfo_i)")).name == "f_g"


def test_ibs_and_ibd_are_symmetric(loaded):
    _, reader, _ = loaded
    a = reader.expression(r"\IBD(G^{(m)}_{ik}, G^{(p)}_{jk})")
    b = reader.expression(r"\IBD(G^{(p)}_{jk}, G^{(m)}_{ik})")
    assert a == b


def test_a_sum_over_the_origins_is_written_out(loaded):
    _, reader, V = loaded
    got = reader.expression(r"\sum_{u,v \in \{m,p\}} \tilde{x}^{(u)}_{ik}\, \tilde{x}^{(v)}_{jk}")
    xs = lambda o, i: V("x_allele_std", o, i, "k")
    want = sum(xs(a, "i") * xs(b, "j") for a in "mp" for b in "mp")
    assert sp.expand(got - want) == 0
    # through a function application too (its placeholder carries only one origin letter)
    got = reader.expression(r"\sum_{u,v \in \{m,p\}} \IBD(G^{(u)}_{ik},G^{(v)}_{jk})")
    assert len(sp.Add.make_args(got)) == 4


def test_the_front_end_reads_set_sums_as_whole_set_sums(loaded):
    _, reader, _ = loaded
    tree = parse_latex(r"\sum_{u \in \{m,p\}} x^{(u)}_{ik}", reader.table)
    assert isinstance(tree, X.Sum) and tree.over == "origin" and tree.lower is None
    with pytest.raises(LatexError, match="not every literal"):
        parse_latex(r"\sum_{u \in \{m\}} x^{(u)}_{ik}", reader.table)
    with pytest.raises(LatexError, match="not a list of index literals"):
        parse_latex(r"\sum_{u \in S} x^{(u)}_{ik}", reader.table)


def test_cases_read_as_a_piecewise_function(loaded):
    _, reader, V = loaded
    sides, rels = reader(IBS_LINES[0])
    assert rels == [":="]
    pw = sides[1][0]
    assert isinstance(pw, sp.Piecewise)
    a, b = V("G_allele", "u", "i", "k"), V("G_allele", "v", "j", "k")
    assert pw.subs({a: 1, b: 1}) == 1 and pw.subs({a: 1, b: 0}) == 0


# -- the piecewise polynomial --------------------------------------------------------------------

def test_a_piecewise_function_of_binary_variables_is_its_polynomial(loaded):
    _, _, V = loaded
    R = Registry(V)
    R.premise("Biallelic", "structural", domains={"G_allele": r"\{0, 1\}"})
    a, b = V("G_allele", "m", "i", "k"), V("G_allele", "p", "j", "k")
    pw = sp.Piecewise((1, sp.Eq(a, b)), (0, True))
    norm = Normalizer(V, R.premises.values())
    assert sp.expand(norm.nf(pw) - (1 - a - b + 2 * a * b)) == 0
    assert norm.used["Biallelic"] == 1
    # without a finite domain it stays as it is
    assert Normalizer(V, []).nf(pw) == pw


@pytest.mark.parametrize("via, status", [(["allele-count"], "verified"),
                                         (["Biallelic"], "verified"),
                                         ([], "failed")])
def test_ibs_line_two_verifies_through_the_allele_count_domain(loaded, via, status):
    _, reader, V = loaded
    doc = _doc([BIALLELIC, _ibs(via)], [ALLELE_COUNT, IBS_DEF])
    R = Registry(V)
    assert premises_from_extractor(doc, reader, R) == []
    # allele-count states no domain but rests on Biallelic, which states G^{(u)}_{ik}'s
    assert R.canonical(["allele-count"]) == {"Biallelic"}
    assert R.premises["eq:ibs"].kind == "definition"
    got, rep = _status(check_document(doc, reader, V, probe=False), "eq:ibs")
    assert got == status, rep.text()


# -- kinship and inbreeding ----------------------------------------------------------------------

ALLELE_KINSHIP = {"id": "eq:allele-kinship-def", "type": "display",
                  "tex": r"\Theta^{(uv)}_{ijk} \;:=\; \IBD(G^{(u)}_{ik},G^{(v)}_{jk})"}
KINSHIP = {"id": "eq:kinship", "type": "display", "category": "R-alg", "follows": "identity",
           "tex": r"\Theta_{ij} \;:=\; \frac{1}{4M} \sum_{k=1}^{M} \sum_{u,v \in \{m,p\}} "
                  r"\IBD(G^{(u)}_{ik},G^{(v)}_{jk}) \;=\; \frac{1}{4M} \sum_{k=1}^{M} "
                  r"\sum_{u,v \in \{m,p\}} \Theta^{(uv)}_{ijk}",
           "lines": [{"via": ["eq:allele-kinship-def"],
                      "tex": r"\Theta_{ij} \;:=\; \frac{1}{4M} \sum_{k=1}^{M} "
                             r"\sum_{u,v \in \{m,p\}} \IBD(G^{(u)}_{ik},G^{(v)}_{jk}) \;=\; "
                             r"\frac{1}{4M} \sum_{k=1}^{M} \sum_{u,v \in \{m,p\}} "
                             r"\Theta^{(uv)}_{ijk}"}]}
RELATEDNESS = {"id": "eq:relatedness", "type": "display", "tex": r"\pi_{ij} \;:=\; 2\Theta_{ij}"}
IBD_SELF = {"id": "ibd-self", "type": "hidden", "category": "C",
            "tex": r"\IBD\big(G^{(u)}_{ik}, G^{(u)}_{ik}\big) = 1"}
_INB = [
    (r"f_i \;:=\; \pi_{ii} - 1 \;=\; 2\Theta_{ii} - 1", ["eq:relatedness"]),
    (r"\;=\; \frac{2}{4M} \sum_{k=1}^{M} \Big[ \Theta^{(mm)}_{iik} + \Theta^{(pp)}_{iik} + "
     r"2\,\Theta^{(mp)}_{iik} \Big] - 1", ["eq:kinship"]),
    (r"\;=\; \frac{1}{2M} \sum_{k=1}^{M} \Big[ 2 + 2\,\Theta^{(mp)}_{iik} \Big] - 1",
     ["ibd-self"]),
    (r"\;=\; \frac{1}{M} \sum_{k=1}^{M} \Theta^{(mp)}_{iik}", []),
]
INBREEDING = {"id": "eq:inbreeding", "type": "display", "category": "R-alg",
              "follows": "identity", "tex": [t for t, _ in _INB],
              "lines": [{"tex": t, "via": v} for t, v in _INB]}
AVERAGE = {"id": "inbreeding-average", "type": "inline", "category": "R-alg",
           "follows": "identity", "dependson": ["eq:inbreeding", "variant-inbreeding-coefficient"],
           "tex": r"f_i = \frac{1}{M} \sum_{k=1}^{M} f_{ik}"}


def _site_def(text):
    return {"id": "variant-inbreeding-coefficient", "symbol": "f_{ik}", "domain": r"\{0,1\}",
            "def": text, "symbols_yaml": ["f_site"]}


def _relatedness_doc(site_def_text):
    return _doc([ALLELE_KINSHIP, KINSHIP, RELATEDNESS, IBD_SELF, INBREEDING, AVERAGE],
                [{"id": "ibd", "symbol": r"\IBD\big(G^{(u)}_{ik}, G^{(v)}_{jk}\big)",
                  "domain": r"\{0,1\}"}, _site_def(site_def_text)])


def test_kinship_and_inbreeding_verify(loaded):
    _, reader, V = loaded
    doc = _relatedness_doc(r"The IBD state of $i$'s two alleles, $\Theta^{(mp)}_{iik}$.")
    report = check_document(doc, reader, V, probe=False)
    for iid in ("eq:kinship", "eq:inbreeding"):
        got, rep = _status(report, iid)
        assert got == "verified", rep.text()
    # line 2 needs IBD(m, p) = IBD(p, m): the function is symmetric; line 3 uses ibd-self
    _, rep = _status(report, "eq:inbreeding")
    (display,) = rep.results
    assert "ibd-self" in display.steps[-2].used


@pytest.mark.parametrize("text, status", [
    (r"The IBD state of $i$'s two alleles, $f_{ik} := \Theta^{(mp)}_{iik}$.", "verified"),
    (r"The IBD state of $i$'s two alleles, $\Theta^{(mp)}_{iik}$.", "failed"),
])
def test_inbreeding_average_uses_the_identitys_result(loaded, text, status):
    """eq:inbreeding defines f_i (its first :=) and establishes f_i = (1/M) sum_k
    Theta^{(mp)}_{iik}; citing it brings that result, tried before the definition."""
    _, reader, V = loaded
    doc = _relatedness_doc(text)
    R = Registry(V)
    premises_from_extractor(doc, reader, R)
    assert R.premises["eq:inbreeding"].kind == "definition"
    assert R.companions["eq:inbreeding"] == ("eq:inbreeding#result",)
    assert "eq:inbreeding#result" in R.canonical(["eq:inbreeding"])
    got, rep = _status(check_document(doc, reader, V, probe=False), "inbreeding-average")
    assert got == status, rep.text()


def test_a_constant_summand_counts_once_per_term():
    k, M = sp.Symbol("k"), sp.Symbol("M", positive=True)
    assert simplify_residual(sp.Sum(1 / M, (k, 1, M)) - 1) == 0
    x = sp.IndexedBase("x")
    assert simplify_residual(sp.Sum(2 + x[k], (k, 1, M)) - 2 * M - sp.Sum(x[k], (k, 1, M))) == 0


# -- premises ------------------------------------------------------------------------------------

def test_an_equation_under_an_index_condition_is_not_a_rule(loaded):
    _, reader, V = loaded
    tex = (r"\E\big[\IBD(G^{(u)}_{ik}, G^{(v)}_{jk})\big] \;=\; 1 - \Big(1 - \frac{1}{2 N_e}"
           r"\Big)^{t - t_F} \;\approx\; \frac{t - t_F}{2 N_e} \qquad (i \neq j) .")
    box = {"id": "Large-Ne", "type": "box", "category": "P-reg", "tex": tex,
           "lines": [{"tex": tex, "via": []}]}
    R = Registry(V)
    warnings = premises_from_extractor(_doc([box]), reader, R)
    assert R.premises["Large-Ne"].rules == ()
    assert any("only under (i \\neq j)" in w for w in warnings)


def test_a_box_reads_its_display_and_its_claims_tex(loaded):
    """The claim's tex key adds breve x := breve G - p_k beside the displayed breve G := ..."""
    _, reader, V = loaded
    shown = (r"\breve{G}^{(h)}_{u(i),k} \;:=\; \big(1 - \Delta^{(h)}_{u(i),k}\big)\, "
             r"G^{(h)}_{u(i),k} \;+\; \Delta^{(h)}_{u(i),k}\, \big(1 - G^{(h)}_{u(i),k}\big) ,")
    claim = (r"\breve{G}^{(h)}_{u(i),k} := \big(1 - \Delta^{(h)}_{u(i),k}\big)\, "
             r"G^{(h)}_{u(i),k} + \Delta^{(h)}_{u(i),k}\, \big(1 - G^{(h)}_{u(i),k}\big) , "
             r"\qquad \breve{x}^{(h)}_{u(i),k} := \breve{G}^{(h)}_{u(i),k} - p_k")
    box = {"id": "Gamete-formation", "type": "box", "category": "S-eq", "tex": claim,
           "lines": [{"tex": shown, "via": []}]}
    R = Registry(V)
    assert premises_from_extractor(_doc([box]), reader, R) == []
    heads = sorted(r.head[1] for r in R.premises["Gamete-formation"].rules)
    assert heads == ["G_gamete", "x_gamete"]        # the shared equation once
