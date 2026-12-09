"""checks.symbolic: moments conditional on an information set (``\\E[X \\mid \\Tinfo]``).

Covers Sections 1.6.3-1.6.4 of relative_covariance.tex: the founder-allele symbols, the
expected IBD symbols, conditioning on ``\\Tinfo`` and ``\\Pinfo`` (what each makes constant),
the tower property, moment facts carried from a finer to a coarser context, the law of total
covariance, ``\\Corr``, and display rows that continue the row before them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("yaml")

from popstatgensim.checks.symbolic import Registry
from popstatgensim.checks.symbolic.adapter import premises_from_extractor
from popstatgensim.checks.symbolic.document import check_document, load_document
from popstatgensim.checks.symbolic.normal import Normalizer
from popstatgensim.checks.symbolic.operators import INDIVIDUALS, Corr, Cov, E, Given, Var

FIXTURES = Path(__file__).parent / "fixtures"
ITEMS = FIXTURES / "psgw_items_v2.json"
MACROS = FIXTURES / "psgw_macros.sty"


@pytest.fixture(scope="module")
def loaded():
    return load_document(ITEMS, MACROS)


def _doc(items, definitions=()):
    cats = {"S-eq": "structural", "S-law": "structural", "R-ped": "result",
            "R-cond": "result", "R-mom": "result"}
    return {"schema_version": 2, "source": "t.tex", "labels": [],
            "categories": {c: {"family": f, "label": ""} for c, f in cats.items()},
            "items": items, "definitions": list(definitions), "terms": [], "revokes": [],
            "edges": [], "warnings": []}


def _ctx(V, *infos):
    return Given(INDIVIDUALS, *[V(i) for i in infos])


XF = r"\mathring{x}^{(u)}_{ik}"
XG = r"\mathring{x}^{(v)}_{jk}"
MOMENTS = {"id": "founder-allele-moments", "type": "hidden", "category": "R-cond",
           "tex": rf"\E\big[{XF} \mid \Tinfo\big] = 0 , \qquad "
                  rf"\Var\big[{XF} \mid \Tinfo\big] = p_k q_k"}
Q_DEF = {"id": "q-shorthand", "type": "display", "tex": r"q_k := 1 - p_k"}


def _step(iid, tex, via):
    return {"id": iid, "type": "inline", "category": "R-cond", "follows": "identity",
            "tex": tex, "dependson": via}


def _check(loaded, items, iid):
    _, reader, V = loaded
    report = check_document(_doc(items), reader, V, probe=False)
    rep = next(i for i in report.items if i.id == iid)
    return rep.status(), rep


# -- reading -------------------------------------------------------------------------------------

def test_conditional_moments_and_new_symbols_read(loaded):
    _, reader, V = loaded
    got = reader.expression(rf"\Cov\big[{XF}, {XG} \;\big|\; \Tinfo\big]")
    assert got == Cov(V("x_founder", "u", "i", "k"), V("x_founder", "v", "j", "k"),
                      _ctx(V, "T_info"))
    assert reader.expression(rf"\Corr[{XF}, {XG} \mid \Pinfo]").func is Corr
    for tex, name in [(r"\mathring{x}^{\perp(u)}_{ik}", "x_founder_perp"),
                      (r"\widehat\Theta^{(uv)}_{ij}", "Theta_uv_hat"),
                      (r"\widehat\Theta_{ij}", "Theta_hat"), (r"\widehat{f}_i", "f_hat")]:
        assert V.family_of(reader.expression(tex)).name == name
    sides, _ = reader(r"\E[G_{ik} \mid p_k] = 0")
    assert sides[0][0] is None and "given a variable" in sides[0][1]


def test_what_a_conditioning_makes_constant(loaded):
    _, _, V = loaded
    T, P = _ctx(V, "T_info"), _ctx(V, "P_info")
    trans = V("T", "u", "i", "k")
    assert V.is_random(trans, INDIVIDUALS) and V.is_random(trans, P)
    assert not V.is_random(trans, T)
    hat = V("f_hat", "i")
    assert V.is_random(hat, INDIVIDUALS) and not V.is_random(hat, P)
    assert not V.is_random(hat, T)                  # T_info refines P_info
    inner = E(V("x_founder", "u", "i", "k"), T)
    assert V.is_random(inner, P) and not V.is_random(inner, T)
    assert V.finer(T, P) and V.finer(P, INDIVIDUALS) and not V.finer(P, T)


def test_tower_property(loaded):
    _, _, V = loaded
    x = V("x_founder", "u", "i", "k")
    T, P = _ctx(V, "T_info"), _ctx(V, "P_info")
    norm = Normalizer(V, [])
    assert norm.nf(E(E(x, T), P)) == E(x, P)
    assert norm.nf(E(E(x, P), T)) == E(x, P)        # constant given the finer information


def test_moment_facts_carry_to_coarser_contexts_only(loaded):
    _, reader, V = loaded
    R = Registry(V)
    assert premises_from_extractor(_doc([MOMENTS]), reader, R) == []
    x = V("x_founder", "u", "i", "k")
    p, q = V("p", "k"), V("q", "k")
    P = _ctx(V, "P_info")
    norm = Normalizer(V, R.resolve(["founder-allele-moments"])[0])
    assert norm.nf(E(x, P)) == 0 and norm.nf(E(x, INDIVIDUALS)) == 0
    assert norm.nf(Var(x, P)) == p * q
    assert norm.nf(E(x ** 2, P)) == p * q
    # a fact given the pedigree says nothing given the transmissions
    R2 = Registry(V)
    stmt = dict(MOMENTS, tex=rf"\E\big[{XF} \mid \Pinfo\big] = 0")
    premises_from_extractor(_doc([stmt]), reader, R2)
    norm = Normalizer(V, R2.resolve(["founder-allele-moments"])[0])
    assert norm.nf(E(x, _ctx(V, "T_info"))) == E(x, _ctx(V, "T_info"))


# -- steps ---------------------------------------------------------------------------------------

def test_law_of_total_covariance_is_built_in(loaded):
    tex = (rf"\E\Big[\Cov\big[{XF}, {XG} \mid \Tinfo\big] \Big| \Pinfo\Big] = "
           rf"\Cov\big[{XF}, {XG} \mid \Pinfo\big] - \Cov\Big[\E\big[{XF} \mid \Tinfo\big], "
           rf"\E\big[{XG} \mid \Tinfo\big] \Big| \Pinfo\Big]")
    status, rep = _check(loaded, [_step("tc", tex, [])], "tc")
    assert status == "verified", rep.text()


@pytest.mark.parametrize("via, status", [(["founder-allele-moments"], "verified"),
                                         ([], "failed")])
def test_correlation_with_equal_variances(loaded, via, status):
    tex = (rf"\frac{{\Cov\big[{XF}, {XG} \mid \Tinfo\big]}}{{p_k q_k}} = "
           rf"\Corr\big[{XF}, {XG} \mid \Tinfo\big]")
    got, rep = _check(loaded, [Q_DEF, MOMENTS, _step("corr", tex, via)], "corr")
    assert got == status, rep.text()


def test_explicit_root_of_equal_variances(loaded):
    """sqrt(Var Var) of two equal variances is that variance, carried from the finer context."""
    tex = (rf"\frac{{\Cov\big[{XF}, {XG} \mid \Pinfo\big]}}{{p_k q_k}} = "
           rf"\frac{{\Cov\big[{XF}, {XG} \mid \Pinfo\big]}}{{\sqrt{{\Var\big[{XF} \mid \Pinfo\big]"
           rf"\, \Var\big[{XG} \mid \Pinfo\big]}}}}")
    got, rep = _check(loaded, [Q_DEF, MOMENTS, _step("root", tex, ["founder-allele-moments"])],
                      "root")
    assert got == "verified", rep.text()


def test_a_long_side_continues_on_the_next_row(loaded):
    """Line 4 of eq:allele-kinship: '( Cov[...]' then '- Cov[E, E] )' on the next row."""
    first = rf"\E\Big[\Cov\big[{XF}, {XG} \mid \Tinfo\big] \Big| \Pinfo\Big]"
    rows = [first,
            rf"\;=\; \Big( \Cov\big[{XF}, {XG} \;\big|\; \Pinfo\big]",
            rf"\qquad\qquad\quad -\; \Cov\Big[\, \E\big[{XF} \mid \Tinfo\big],\, "
            rf"\E\big[{XG} \mid \Tinfo\big] \;\Big|\; \Pinfo \Big] \Big)"]
    item = {"id": "ltc", "type": "display", "category": "R-cond", "follows": "identity",
            "tex": [rows[0] + rows[1], rows[2]],
            "lines": [{"tex": rows[0] + rows[1], "via": ["a"]},
                                   {"tex": rows[2], "via": ["b"]}]}
    got, rep = _check(loaded, [item], "ltc")
    assert got == "verified", rep.text()
    text = rep.text()
    assert "cited but not encoded: a" in text and "cited but not encoded: b" in text
    assert "unclosed" not in text and "unexpected" not in text


def test_an_identity_case_split_on_founder_alleles_is_not_checkable(loaded):
    """Whether two alleles copy one founder allele is not a value comparison the algebra
    decides: the step is outside the check, not failed."""
    tex = (rf"\begin{{cases}} 1 & {XF} = {XG} \\ 0 & {XF} \neq {XG} \end{{cases}} = "
           rf"\frac{{\Cov\big[{XF}, {XG} \mid \Tinfo\big]}}{{p_k q_k}}")
    got, rep = _check(loaded, [Q_DEF, MOMENTS, _step("cs", tex, ["founder-allele-moments"])],
                      "cs")
    assert got == "not_checkable" and "case split" in rep.text()


# -- citation notes ------------------------------------------------------------------------------

@pytest.mark.parametrize("tex, implicit", [(r"2\, p_k q_k = p_k q_k + q_k p_k", ()),
                                           (r"q_k = 1 - p_k", ("q-shorthand",))])
def test_uncited_definitions_are_reported_only_when_needed(loaded, tex, implicit):
    """Definitions unfold eagerly: one a step does not need is not reported as used."""
    _, reader, V = loaded
    report = check_document(_doc([Q_DEF, _step("s", tex, [])]), reader, V, probe=False)
    rep = next(i for i in report.items if i.id == "s")
    (res,) = rep.results
    assert res.status == "verified" and res.implicit == implicit
