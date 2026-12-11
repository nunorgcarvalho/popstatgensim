"""Tests of checks.symbolic: the SymPy verification of the document's identity steps."""

from __future__ import annotations

from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")

from popstatgensim.checks.symbolic import (E, INDIVIDUALS, VARIANTS, Checker, Cov, Display,
                                           Family, Line, Registry, Step, Var)
from popstatgensim.checks.symbolic import relative_covariance as rc
from popstatgensim.checks.symbolic.adapter import (AdapterError, ExprReader,
                                                   items_from_extractor, latex_reader,
                                                   strip_markup)
from popstatgensim.checks.symbolic.normal import Normalizer, numeric_probe, simplify_residual
from popstatgensim.checks.core import expr as X

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def V():
    return rc.vocabulary()


@pytest.fixture(scope="module")
def R(V):
    return rc.registry(V)


@pytest.fixture(scope="module")
def checker(R):
    return Checker(R)


@pytest.fixture(scope="module")
def idx(V):
    return V.index("i"), V.index("k"), V.index("u")


# -- operators and vocabulary ------------------------------------------------------------------

def test_moment_nodes_stay_unevaluated_and_print_with_brackets(V, idx):
    i, k, u = idx
    e = E(V("G", i, k), INDIVIDUALS)
    assert isinstance(e, E) and e.over == INDIVIDUALS
    assert str(e) == "E[G[i, k]]"
    assert str(Var(V("beta", k), VARIANTS)) == "Var_variants[beta[k]]"
    assert str(Cov(V("x", i, k), V("G", i, k), INDIVIDUALS)) == "Cov[x[i, k], G[i, k]]"
    assert r"\mathrm{E}" in sp.latex(e)


def test_origin_literal_p_is_not_the_allele_frequency(V, idx):
    i, k, _ = idx
    pat = V.literal("origin", "p")
    allele = V("G_allele", "p", i, k)
    assert allele.indices[0] == pat
    assert V.obj("p").label != pat                  # both print "p", but differ
    assert V.family_of(V("p", k)).name == "p"
    assert V.family_of(pat) is None


def test_randomness_depends_on_the_averaging_context(V, idx):
    i, k, u = idx
    expr = V("beta", k) * V("G", i, k) + V("p", k)
    assert V.random_atoms(expr, INDIVIDUALS) == {V("G", i, k)}
    assert V.random_atoms(expr, VARIANTS) == {V("beta", k), V("G", i, k), V("p", k)}
    assert not V.is_random(E(V("G", i, k), INDIVIDUALS), INDIVIDUALS)   # a moment is a number


def test_vocabulary_rejects_wrong_index_counts_and_samples(V):
    with pytest.raises(ValueError, match="takes 3 indices"):
        V("G_allele", "i", "k")
    with pytest.raises(ValueError, match="sample"):
        Family("z", sample="complex")
    with pytest.raises(ValueError, match="only a function"):
        Family("z", heads=("z",))


# -- premises -----------------------------------------------------------------------------------

def test_rule_wildcards_are_the_index_letters_only(R, V, idx):
    i, k, u = idx
    rule = R.rule(E(V("G_allele", u, i, k), INDIVIDUALS), V("p", k))
    assert {w.name for w in rule.lhs.atoms(sp.Wild)} == {"u_", "i_", "k_"}
    lin = R.premises["eq:linearity"].rules[0]
    assert {w.name for w in lin.lhs.atoms(sp.Wild)} == {"i_", "k_"}   # m and p stay literals
    assert rule.apply(E(V("G_allele", "m", "j", "l"), INDIVIDUALS)) == V("p", "l")
    assert rule.apply(E(V("x_allele", u, i, k), INDIVIDUALS)) is None


def test_rule_left_side_must_be_a_single_node(R, V, idx):
    i, k, _ = idx
    with pytest.raises(ValueError, match="left side"):
        R.rule(V("p", k) + V("q", k), sp.S.One)


def test_aliases_resolve_and_missing_ids_are_reported(R):
    premises, missing = R.resolve(["Additive-phenotype", "Linearity", "no-such-item"])
    assert {p.id for p in premises} == {"eq:additive-pheno-y", "eq:additive-pheno-g",
                                        "eq:additive-pheno-e", "eq:linearity"}
    assert missing == ["no-such-item"]
    assert {p.id for p in R.definitions()} >= {"eq:genotype", "def:q", "def:delta"}


def test_provisional_ids_are_registered(R):
    for pid in rc.PROVISIONAL_IDS:
        assert pid in R


# -- the normalizer -----------------------------------------------------------------------------

def _norm(R, ids):
    cited, missing = R.resolve(ids)
    assert not missing
    have = {p.id for p in cited}
    return Normalizer(R.vocab, cited + [p for p in R.definitions() if p.id not in have])


def test_expectation_is_linear_and_pulls_out_constants(R, V, idx):
    i, k, u = idx
    n = _norm(R, ["eq:allele-freq"])
    got = n.nf(E(3 * V("beta", k) * V("G_allele", u, i, k) + V("p", k), INDIVIDUALS))
    assert sp.simplify(got - (3 * V("beta", k) * V("p", k) + V("p", k))) == 0


def test_cited_fact_is_used_before_definitions_unfold_inside_a_moment(R, V, idx):
    """E[beta_k G_ik] with only genotype-mean cited: G_ik must not be unfolded first (that would
    leave E[G^(m)], which no cited premise gives)."""
    i, k, _ = idx
    n = _norm(R, ["genotype-mean"])
    got = n.nf(E(V("beta", k) * V("G", i, k), INDIVIDUALS))
    assert got == 2 * V("beta", k) * V("p", k)
    assert n.used["genotype-mean"] == 1 and "eq:genotype" not in n.used


def test_finite_domain_reduces_powers(R, V, idx):
    i, k, u = idx
    n = _norm(R, ["Biallelic"])
    assert n.nf(V("G_allele", u, i, k) ** 3) == V("G_allele", u, i, k)
    n = _norm(R, [])
    assert n.nf(V("delta", k) ** 3) == V("delta", k)          # def:delta is a definition
    assert n.nf(V("delta", k) ** 2) == 1


def test_independence_factors_an_expectation(R, V, idx):
    _, k, _ = idx
    f = V.obj("f_beta")(V("B_info", k))
    n = _norm(R, ["Effects-sign"])
    assert n.nf(E(V("delta", k) * f, VARIANTS)) == 0
    n = _norm(R, [])
    assert n.nf(E(V("delta", k) * f, VARIANTS)) == E(V("delta", k) * f, VARIANTS)


def test_independence_is_specific_to_its_context(R, V, idx):
    _, k, _ = idx
    f = V.obj("f_beta")(V("B_info", k))
    n = _norm(R, ["Effects-sign"])
    expr = E(V("delta", k) * f, INDIVIDUALS)           # neither is random over individuals
    assert n.nf(expr) == V("delta", k) * f


def test_covariance_is_bilinear(R, V, idx):
    i, k, _ = idx
    a, b = V("G_allele", "m", i, k), V("G_allele", "p", i, k)
    n = _norm(R, ["eq:allele-freq", "Biallelic"])
    got = n.nf(Cov(a + b + V("p", k), 2 * b, INDIVIDUALS))
    want = 2 * (E(a * b, INDIVIDUALS) - V("p", k) ** 2) + 2 * (V("p", k) - V("p", k) ** 2)
    assert sp.expand(got - want) == 0


def test_a_rule_cycle_hits_the_budget(V, idx):
    _, k, _ = idx
    reg = Registry(V)
    reg.premise("a", "structural", equations=[(V("p", k), V("q", k) + 1)])
    reg.premise("b", "structural", equations=[(V("q", k), V("p", k) - 1)])
    r = Checker(reg, max_steps=500).check_step(Step("cyc", V("p", k), sp.S.Zero,
                                                    cites=("a", "b")))
    assert r.status == "not_checkable" and "exceeded" in r.reason


def test_sums_are_compared_term_by_term(V, idx):
    i, k, _ = idx
    l = V.index("l")
    a = sp.Sum(V("beta", k) * V("G", i, k), (k, 1, V("M")))
    b = sp.Sum(V("beta", l) * V("G", i, l), (l, 1, V("M")))
    assert simplify_residual(a - b) == 0
    c = sp.Sum(2 * V("beta", l) * V("p", l), (l, 1, V("M")))
    rest = simplify_residual(a - c - sp.Sum(V("beta", k) * (V("G", i, k) - 2 * V("p", k)),
                                            (k, 1, V("M"))))
    assert rest == 0


# -- the worked cases ---------------------------------------------------------------------------

WORKED_IDS = ["genotype-mean", "allele-var", "centered-mean", "eq:centered-genotype",
              "centered-var", "standardized-allele-var", "eq:genetic-value",
              "Effects-first-moment-zero", "effect-size-square"]


def test_worked_items_cover_the_task(V):
    assert [it.id for it in rc.worked_items(V)] == WORKED_IDS


@pytest.mark.parametrize("item_id", WORKED_IDS)
def test_worked_case_verifies(checker, V, item_id):
    item = next(it for it in rc.worked_items(V) if it.id == item_id)
    result = checker.check(item)
    assert result.status == "verified", result.summary()


def test_genetic_value_uses_each_line_justification(checker, V):
    item = next(it for it in rc.worked_items(V) if it.id == "eq:genetic-value")
    result = checker.check(item)
    by_id = {r.step.id: r for r in result.steps}
    assert set(by_id) == {"eq:genetic-value/1.1", "eq:genetic-value/1.2",
                          "eq:genetic-value/2", "eq:genetic-value/3"}
    assert set(by_id["eq:genetic-value/1.2"].used) == {"Additivity", "Linearity",
                                                       "genotype-mean"}
    assert by_id["eq:genetic-value/3"].used == ("eq:standardized", "eq:standardized-effect")
    assert result.unused_via == {}       # every \via id is needed by some step of its line


def test_definitions_in_a_chain_are_listed_not_checked(checker, V):
    item = next(it for it in rc.worked_items(V) if it.id == "eq:centered-genotype")
    result = checker.check(item)
    assert len(result.definitions) == 1 and len(result.steps) == 1
    assert "[definition]" in result.summary()


def test_uncited_definitions_are_reported(checker, V):
    item = next(it for it in rc.worked_items(V) if it.id == "allele-var")
    result = checker.check(item)
    assert result.used == ("Biallelic", "eq:allele-freq") and result.implicit == ("def:q",)


def test_effect_size_moments_average_over_variants(checker, V, idx):
    _, k, _ = idx
    r = checker.check_step(Step("s", E(V("beta", k), INDIVIDUALS), V("beta", k)))
    assert r.status == "verified"               # a fixed effect size, over individuals
    r = checker.check_step(Step("s", E(V("beta", k), VARIANTS), sp.S.Zero,
                                cites=("eq:effect-size-function",)))
    assert r.status == "failed"                  # without Effects-sign it does not follow
    assert r.unresolved


# -- failures and things that are not checkable -------------------------------------------------

@pytest.fixture(scope="module")
def demos(checker, V):
    return {it.id: checker.check(it) for it in rc.failure_demos(V)}


def test_wrong_constant_fails_with_its_residual(demos):
    r = demos["demo:wrong-constant"]
    assert r.status == "failed" and r.residual == sp.Rational(-1, 2)
    assert "nonzero constant" in r.reason
    assert "residual (lhs - rhs): -1/2" in r.summary()


def test_wrong_line_fails_with_a_readable_residual(demos, V, idx):
    i, k, _ = idx
    r = demos["demo:wrong-line"]
    assert r.status == "failed"
    (step,) = r.steps
    want = sp.Sum((1 - sp.sqrt(2 * V("p", k) * V("q", k))) * V("beta", k) * V("x", i, k),
                  (k, 1, V("M")))
    assert simplify_residual(step.residual - want) == 0
    assert step.residual_unfolded != step.residual


def test_missing_premise_shows_the_moment_it_needs(demos, V, idx):
    i, k, _ = idx
    r = demos["demo:var-genotype"]
    pair = E(V("G_allele", "m", i, k) * V("G_allele", "p", i, k), INDIVIDUALS)
    assert r.status == "failed" and r.unresolved == (pair,)
    assert sp.expand(r.residual - (2 * pair - 2 * V("p", k) ** 2)) == 0
    r = demos["demo:uncited-Biallelic"]
    assert r.status == "failed"
    assert r.unresolved == (E(V("G_allele", "u", i, k) ** 2, INDIVIDUALS),)


def test_approximation_is_not_checkable(demos):
    r = demos["demo:approximation"]
    assert r.status == "not_checkable" and "approximations" in r.reason


def test_report_lists_every_verdict():
    text = rc.report()
    assert "[verified]" in text and "[failed]" in text and "[not_checkable]" in text


def test_wrong_parameter_step_gets_a_synthetic_counterexample(checker, V, idx):
    i, k, _ = idx
    r = checker.check_step(Step("s", E(V("G", i, k), INDIVIDUALS), V("p", k),
                                cites=("genotype-mean",)))
    assert r.status == "failed" and r.residual == V("p", k)
    assert set(r.counterexample["point"]) == {"p[k]"}
    assert 0 < r.counterexample["value"] < 1


def test_residual_sympy_cannot_close_but_vanishes_numerically(checker, V, idx):
    _, k, _ = idx
    r = checker.check_step(Step("s", sp.sqrt(V("p", k) ** 2), V("p", k)))
    assert r.status == "not_checkable" and "vanishes" in r.reason


def test_missing_citation_makes_a_failure_not_checkable(checker, V, idx):
    i, k, _ = idx
    ok = checker.check_step(Step("s", E(V("G", i, k), INDIVIDUALS), 2 * V("p", k),
                                 cites=("genotype-mean", "not-encoded")))
    assert ok.status == "verified" and ok.missing == ("not-encoded",)
    bad = checker.check_step(Step("s", Var(V("x", i, k), INDIVIDUALS), 2 * V("p", k) *
                                  V("q", k), cites=("eq:allele-freq", "not-encoded")))
    assert bad.status == "not_checkable" and "does not encode" in bad.reason


def test_numeric_probe_skips_what_it_cannot_evaluate(V, idx):
    i, k, _ = idx
    assert numeric_probe(E(V("G", i, k), INDIVIDUALS), V) is None
    assert numeric_probe(V.obj("f_beta")(V("B_info", k)), V) is None
    values = numeric_probe(V("delta", k) ** 2 - 1, V)
    assert values and all(abs(v) < 1e-12 for _, v in values)


# -- the input adapter --------------------------------------------------------------------------

def test_expr_reader_maps_trees_to_the_vocabulary(V, idx):
    i, k, u = idx
    tree = X.Stat("var", (X.Op("div", (X.Sym("x_allele", (("u", "u"), ("i", "i"), ("k", "k"))),
                                       X.Op("sqrt", (X.Num(2),)))),))
    got = ExprReader(V)(tree)
    assert got == Var(V("x_allele", u, i, k) / sp.sqrt(2), INDIVIDUALS)
    tree = X.Sum("l", X.Sym("beta", (("k", "l"),)), over="site")
    assert ExprReader(V)(tree) == sp.Sum(V("beta", "l"), (V.index("l"), 1, V("M")))
    assert ExprReader(V, "variants")(X.Stat("mean", (X.Sym("beta", (("k", "k"),)),))) == \
        E(V("beta", k), VARIANTS)
    assert ExprReader(V)(X.Num(0.5)) == sp.Rational(1, 2)


@pytest.mark.parametrize("tree, reason", [
    (X.Stat("mean", (X.Sym("G", (("i", "i"), ("k", "k"))),), given=(X.Sym("p", (("k", "k"),)),)),
     "conditional"),
    (X.Sum("l", X.Sym("beta", (("k", "l"),)), excluding="k", over="site"), "excluding"),
    (X.Sym("Z_A"), "no family"),
    (X.Sym("G", (("i", "i"), ("k", "k+1"))), "index expression"),
    (X.Sym("G", (("i", "q(i)"), ("k", "k"))), "index expression"),     # q is not an origin
    (X.Stat("corr", (X.Sym("p", (("k", "k"),)),)), "corr"),       # one argument
])
def test_expr_reader_rejects_what_it_does_not_read(V, tree, reason):
    with pytest.raises(AdapterError, match=reason):
        ExprReader(V)(tree)


def test_strip_markup():
    out = strip_markup(r"\;&=\; \beta_k \via{eq:a, B} \label{eq:x}")
    assert out.split() == [r"\;", r"=\;", r"\beta_k"]
    assert "via" not in out and "label" not in out and "&" not in out


@pytest.fixture(scope="module")
def parse(V):
    yaml = pytest.importorskip("yaml")
    from popstatgensim.checks.core.latex import MacroTable, SymbolTable
    raw = yaml.safe_load((FIXTURES / "psgw_symbols.yaml").read_text())
    literals = next(e["literals"] for e in raw if "literals" in e)
    macros = MacroTable.from_sty((FIXTURES / "psgw_macros.sty").read_text())
    table = SymbolTable([e for e in raw if "literals" not in e], macros, literals)
    return latex_reader(table, V)


EXTRACTED = [
    {"id": "genotype-mean", "follows": "identity", "dependson": ["eq:genotype", "eq:allele-freq"],
     "tex": r"\E[G_{ik}] = 2 p_k"},
    {"id": "allele-var", "follows": "identity", "dependson": ["Biallelic", "eq:allele-freq"],
     "tex": r"\Var[G_{ik}^{(u)}] = p_k q_k"},
    {"id": "centered-mean", "follows": "identity", "dependson": ["eq:centered", "eq:allele-freq"],
     "tex": r"\E[x_{ik}^{(u)}] = \E[x_{ik}] = 0"},
    {"id": "standardized-allele-var", "follows": "identity",
     "dependson": ["eq:standardized", "centered-var"],
     "tex": r"\Var[\tilde{x}_{ik}^{(u)}] = \tfrac12"},
    {"id": "eq:genetic-value", "follows": "identity", "lines": [
        {"tex": r"g_i \;=\; f_g(\Ginfo_i) - \E\big[f_g(\Ginfo_i)\big] \;&=\; \sum_{k=1}^{M} "
                r"\beta_k \big(G_{ik} - 2p_k\big) \via{eq:additive-pheno-g, Additivity, "
                r"Linearity, genotype-mean}",
         "via": ["eq:additive-pheno-g", "Additivity", "Linearity", "genotype-mean"]},
        {"tex": r"\;&=\; \sum_{k=1}^{M} \beta_k\, x_{ik} \via{eq:centered-genotype}",
         "via": ["eq:centered-genotype"]},
        {"tex": r"\;&=\; \sum_{k=1}^{M} \tilde{\beta}_k\, \tilde{x}_{ik} "
                r"\via{eq:standardized, eq:standardized-effect}",
         "via": ["eq:standardized", "eq:standardized-effect"]}]},
    {"id": "eq:var-x", "follows": "approximation", "tex": r"\Var[x_{ik}] \approx 2 p_k q_k"},
]


def test_document_latex_checks_through_the_front_end(parse, checker):
    items = items_from_extractor(EXTRACTED, parse)
    assert [it.id for it in items] == ["genotype-mean", "allele-var", "centered-mean",
                                       "standardized-allele-var", "eq:genetic-value"]
    results = {it.id: checker.check(it) for it in items}
    for rid in ("genotype-mean", "allele-var", "centered-mean", "standardized-allele-var"):
        assert results[rid].status == "verified", results[rid].summary()
    gv = {r.step.id: r for r in results["eq:genetic-value"].steps}
    assert gv["eq:genetic-value/2"].status == "verified"
    assert gv["eq:genetic-value/3"].status == "verified"
    # The function applications of line 1 parse, but the fixture table lacks \Ginfo_i (the
    # extended table of test_symbolic_markup.py has it, and there line 1 verifies).
    for sid in ("eq:genetic-value/1.1", "eq:genetic-value/1.2"):
        assert gv[sid].status == "not_checkable"
        assert "undeclared-symbol" in gv[sid].reason and "f_g" in gv[sid].reason


def test_extracted_and_hand_encoded_steps_agree(parse, V):
    hand = {it.id: it for it in rc.worked_items(V)}
    for item in items_from_extractor(EXTRACTED[:4], parse):
        h = hand[item.id]
        if isinstance(item, Step):
            assert (item.lhs, item.rhs, item.cites) == (h.lhs, h.rhs, h.cites)
        else:
            assert item.start == h.start and item.via == h.via
            assert [r for _, r in item.lines[0].relations] == \
                [r for _, r in h.lines[0].relations]
    extracted = items_from_extractor([EXTRACTED[4]], parse)[0]
    for got, want in zip(extracted.lines[1:], hand["eq:genetic-value"].lines[1:]):
        assert got.relations == want.relations and got.via == want.via


def test_results_render_as_json_and_in_the_documents_notation(checker, V, demos):
    import json
    item = next(it for it in rc.worked_items(V) if it.id == "eq:genetic-value")
    record = checker.check(item).to_dict(V.latex)
    json.dumps(record)
    assert record["status"] == "verified" and len(record["steps"]) == 4
    assert r"\tilde{\beta}_{k}" in record["steps"][-1]["rhs_latex"]
    bad = demos["demo:var-genotype"].to_dict(V.latex)
    assert bad["status"] == "failed"
    assert r"G^{(m)}_{ik} G^{(p)}_{ik}" in bad["residual_latex"]
    assert V.latex(V.obj("f_beta")(V("B_info", "k"))) == r"f^{(y)}_{\beta}(\mathcal{B}_{k})"


def test_extractor_items_need_a_left_side_and_continuations(parse):
    with pytest.raises(AdapterError, match="no left side"):
        items_from_extractor([{"id": "a", "follows": "identity",
                               "lines": [{"tex": r"= p_k"}]}], parse)
    with pytest.raises(AdapterError, match="does not start with a relation"):
        items_from_extractor([{"id": "a", "follows": "identity",
                               "lines": [{"tex": r"p_k = q_k"}, {"tex": r"q_k = p_k"}]}], parse)
    # a continuation (an operator first, or after an open parenthesis) joins the row before it
    (d,) = items_from_extractor([{"id": "a", "follows": "identity", "lines": [
        {"tex": r"p_k = \big( q_k", "via": ["x"]},
        {"tex": r"\qquad -\; p_k \big)", "via": ["y"]}]}], parse)
    assert d.cites == ("x", "y") and d.rhs is not None and not d.problem


def test_display_line_with_unreadable_start(checker, V, idx):
    _, k, _ = idx
    d = Display("d", None, [Line([("=", V("p", k))])], start_problem="cannot read it")
    (r,) = checker.check(d).steps
    assert r.status == "not_checkable" and "cannot read it" in r.reason


def test_warning_demos_verify_and_warn(checker, V):
    got = {it.id: checker.check(it) for it in rc.warning_demos(V)}
    over, missing = got["demo:over-cited"], got["demo:not-encoded"]
    assert over.status == "verified" and over.warnings == ("cited but not needed: Biallelic",)
    assert missing.status == "verified" and missing.warnings == ("cited but not encoded: HWE",)
    assert "Warning demos" in rc.report(probe=False)


# -- parent index expressions (u(i), m(i), m(p(i))) --------------------------------------------

def test_a_parent_index_is_that_parents_variable(V, idx):
    from popstatgensim.checks.symbolic.vocabulary import Parent
    i, k, u = idx
    m, p = V.literal("origin", "m"), V.literal("origin", "p")
    read = ExprReader(V)
    got = read(X.Sym("x", (("i", "m(i)"), ("k", "k"))))
    assert got == V("x", Parent(m, i), k)
    assert read(X.Sym("x_allele", (("u", "p"), ("i", "u(i)"), ("k", "k")))) == \
        V("x_allele", p, Parent(u, i), k)
    # nesting: m(p(i)) is the paternal grandmother
    assert read(X.Sym("g", (("i", "m(p(i))"),))) == V("g", Parent(m, Parent(p, i)))
    assert V("x", "m(i)", "k") == got
    assert V.latex(got) == "x_{m(i)k}"
    # a rule over u and i reaches inside the parent: x^(u)_ik = x_{u(i),k}/2 + resid at u = m
    R = Registry(V)
    rule = R.rule(V("x_perp_allele", u, i, k), V("x_allele", u, i, k) - V("x", Parent(u, i), k) / 2)
    assert rule.apply(V("x_perp_allele", m, i, k)) == \
        V("x_allele", m, i, k) - V("x", Parent(m, i), k) / 2


def test_a_rule_that_recurses_through_a_parent_applies_once(V, idx):
    from popstatgensim.checks.symbolic.vocabulary import Parent
    i, k, _ = idx
    m, p = V.literal("origin", "m"), V.literal("origin", "p")
    R = Registry(V)
    # x_ik = x_{m(i),k}/2 + x_{p(i),k}/2 + resid: applied again to x_{m(i),k} it would never end
    rule = R.rule(V("x", i, k), V("x", Parent(m, i), k) / 2 + V("x", Parent(p, i), k) / 2
                  + V("x_perp", i, k))
    assert rule.apply(V("x", i, k)) is not None
    assert rule.apply(V("x", Parent(m, i), k)) is None
    # a rule that does not recurse still applies at a parent
    plain = R.rule(V("x", i, k), V("x_allele", m, i, k) + V("x_allele", p, i, k))
    assert plain.apply(V("x", Parent(m, i), k)) == \
        V("x_allele", m, Parent(m, i), k) + V("x_allele", p, Parent(m, i), k)


def test_moment_powers_print(V, idx):
    i, k, _ = idx
    assert V.latex(E(V("G", i, k), INDIVIDUALS) ** 2) == r"\mathrm{E}\left[G_{ik}\right]^{2}"
