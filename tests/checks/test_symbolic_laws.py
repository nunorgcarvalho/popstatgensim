"""checks.symbolic: distribution statements (``X \\sim \\mathrm{Bernoulli}(p)``) read as premises.

A law gives the moment rules ``E[X] -> mean`` and ``Var[X] -> variance`` in the item's averaging
context and its support as X's domain; a qualifier that restricts the indices (``for every
founder i``) leaves the statement read but not encoded, like an equation under an index
condition.
"""

from __future__ import annotations

from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("yaml")

from popstatgensim.checks.symbolic import Registry
from popstatgensim.checks.symbolic.adapter import (distribution_of, items_from_extractor,
                                                   premises_from_extractor)
from popstatgensim.checks.symbolic.document import check_document, load_document
from popstatgensim.checks.symbolic.operators import INDIVIDUALS, E, Var

FIXTURES = Path(__file__).parent / "fixtures"
ITEMS = FIXTURES / "psgw_items_v2.json"
MACROS = FIXTURES / "psgw_macros.sty"


@pytest.fixture(scope="module")
def loaded():
    return load_document(ITEMS, MACROS)


def _doc(items, definitions=()):
    cats = {"S-eq": "structural", "S-dom": "structural", "S-law": "structural",
            "P-reg": "parameter", "P-in": "parameter", "R-alg": "result", "R-mom": "result",
            "R-cond": "result", "C": "other"}
    return {"schema_version": 2, "source": "t.tex", "labels": [],
            "categories": {c: {"family": f, "label": ""} for c, f in cats.items()},
            "items": items, "definitions": list(definitions), "terms": [], "revokes": [],
            "edges": [], "warnings": []}


def _box(iid, tex, category="S-law"):
    return {"id": iid, "type": "box", "kind": "assumption", "category": category, "tex": tex,
            "lines": [{"tex": tex, "via": []}]}


ASSORTMENT = r"T^{(u)}_{ik} \sim \mathrm{Bernoulli}(\tfrac12),"
FOUNDERS = (r"G^{(u)}_{ik} \;\sim\; \mathrm{Bernoulli}(p_k) \qquad \text{for every founder } i "
            r"\text{ and all } u, k .")


@pytest.mark.parametrize("tex, law, args, qualifier", [
    (ASSORTMENT, "Bernoulli", [r"\tfrac12"], ""),
    (r"X \sim \mathcal{N}(0, \sigma^2)", "Normal", ["0", r"\sigma^2"], ""),
    (r"G_{ik} \sim \mathrm{Binomial}(2, p_k)", "Binomial", ["2", "p_k"], ""),
    (r"Y \sim \operatorname{Pois}(\lambda)", "Poisson", [r"\lambda"], ""),
    (r"T^{(u)}_{ik} \sim \mathrm{Bernoulli}\big(\tfrac12\big) \qquad \text{for all } u, k",
     "Bernoulli", [r"\tfrac12"], r"\qquad \text{for all } u, k"),
])
def test_distribution_statements_parse(tex, law, args, qualifier):
    var, got_law, got_args, got_qualifier = distribution_of(tex)
    assert (got_law, got_args) == (law, args)
    assert got_qualifier.replace(" ", "") == qualifier.replace(" ", "")
    assert var


def test_an_equation_is_not_a_distribution_statement():
    assert distribution_of(r"\E[G^{(u)}_{ik}] = p_k") is None
    assert distribution_of(r"a \sim b") is None         # no law applied to parameters


def test_bernoulli_gives_mean_variance_and_support(loaded):
    _, reader, V = loaded
    R = Registry(V)
    assert premises_from_extractor(_doc([_box("Independent-assortment", ASSORTMENT)]),
                                   reader, R) == []
    p = R.premises["Independent-assortment"]
    T = V("T", "u", "i", "k")
    assert p.kind == "structural"
    assert [d.tex for d in p.domains] == [r"\{0, 1\}"] and p.domains[0].family == "T"
    assert {r.apply(E(T, INDIVIDUALS)) for r in p.rules} - {None} == {sp.Rational(1, 2)}
    assert {r.apply(Var(T, INDIVIDUALS)) for r in p.rules} - {None} == {sp.Rational(1, 4)}


def test_a_restricting_qualifier_is_read_but_not_encoded(loaded):
    _, reader, V = loaded
    R = Registry(V)
    warnings = premises_from_extractor(_doc([_box("Founder-alleles", FOUNDERS)]), reader, R)
    p = R.premises["Founder-alleles"]
    assert p.rules == () and p.domains == ()
    assert any("for every founder" in w and "not encoded" in w for w in warnings)


def test_unknown_law_and_wrong_arity_warn(loaded):
    _, reader, V = loaded
    R = Registry(V)
    warnings = premises_from_extractor(_doc([
        _box("A", r"T^{(u)}_{ik} \sim \mathrm{Cauchy}(0, 1)"),
        _box("B", r"T^{(u)}_{ik} \sim \mathrm{Bernoulli}(p_k, q_k)")]), reader, R)
    assert any("Cauchy" in w and "not read" in w for w in warnings)
    assert any("takes 1 parameter" in w for w in warnings)


def test_a_law_beside_a_definition_in_one_box(loaded):
    """Gamete-formation with the mutation law in its tex: the := and the law are both read."""
    _, reader, V = loaded
    tex = (r"\breve{G}^{(h)}_{u(i),k} := \big(1 - \Delta^{(h)}_{u(i),k}\big)\, G^{(h)}_{u(i),k}"
           r" + \Delta^{(h)}_{u(i),k}\, \big(1 - G^{(h)}_{u(i),k}\big) , \qquad "
           r"\Delta^{(h)}_{u(i),k} \sim \mathrm{Bernoulli}(\nu)")
    R = Registry(V)
    assert premises_from_extractor(_doc([_box("Gamete-formation", tex, "S-eq")]), reader, R) == []
    p = R.premises["Gamete-formation"]
    heads = sorted(str(r.head) for r in p.rules)
    assert any("G_gamete" in h for h in heads)
    assert sum("moment" in h for h in heads) == 2
    assert [d.family for d in p.domains] == ["Delta"]


@pytest.mark.parametrize("via, status", [(["Independent-assortment"], "verified"),
                                         ([], "not_checkable")])
def test_a_step_uses_the_law_when_it_cites_it(loaded, via, status):
    """E[(T - 1/2)^2] = 1/4 from T ~ Bernoulli(1/2) alone (its support reduces T^2)."""
    _, reader, V = loaded
    tex = r"\E\Big[\big(T^{(u)}_{ik} - \tfrac12\big)^2\Big] = \tfrac14"
    step = {"id": "t-dev", "type": "inline", "category": "R-mom", "follows": "identity",
            "tex": tex, "dependson": via}
    doc = _doc([_box("Independent-assortment", ASSORTMENT), step])
    report = check_document(doc, reader=reader, vocab=V)
    rep = next(i for i in report.items if i.id == "t-dev")
    assert rep.status() == status if status == "verified" else rep.status() != "verified"
