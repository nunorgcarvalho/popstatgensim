"""checks.symbolic, round 2: the settled psgw markup, LaTeX domains, function applications,
premises built from extractor items, and over-citation warnings.

The items below are what the psgw extractor would emit for Sections 1.1 to 1.2.2 of
relative_covariance.tex under the categorized rewrite (the extractor does not exist yet; its
JSON shape is provisional and lives only in checks.symbolic.adapter). Their LaTeX is the
document's own, with the rewrite's decisions applied (eq:allele-freq flipped, the new sign box).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
yaml = pytest.importorskip("yaml")

from popstatgensim.checks.core.latex import MacroTable, SymbolTable
from popstatgensim.checks.symbolic import (DRAWS, E, INDIVIDUALS, VARIANTS, Checker, Domain,
                                           Registry, Step, Var, over_symbol)
from popstatgensim.checks.symbolic import relative_covariance as rc
from popstatgensim.checks.symbolic.adapter import (AdapterError, ExprReader, LatexReader,
                                                   _space_scripts, items_from_extractor,
                                                   premises_from_extractor)
from popstatgensim.checks.symbolic.domains import parse_domain, split_membership

FIXTURES = Path(__file__).parent / "fixtures"

#: Symbols the fixture table lacks, for Section 1.2.2 and line 1 of eq:genetic-value.
EXTRA_SYMBOLS = [
    {"tex": r"\Ginfo_{i}", "id": "G_info", "indices": {"i": "individual"}},
    {"tex": r"\Einfo_{i}", "id": "E_info", "indices": {"i": "individual"}},
    {"tex": r"\Binfo_{k}", "id": "B_info", "indices": {"k": "site"}},
    {"tex": r"\delta_{k}", "id": "delta", "indices": {"k": "site"}},
]


@pytest.fixture(scope="module")
def V():
    return rc.vocabulary()


@pytest.fixture(scope="module")
def parse(V):
    raw = yaml.safe_load((FIXTURES / "psgw_symbols.yaml").read_text())
    literals = next(e["literals"] for e in raw if "literals" in e)
    macros = MacroTable.from_sty((FIXTURES / "psgw_macros.sty").read_text())
    table = SymbolTable([e for e in raw if "literals" not in e] + EXTRA_SYMBOLS, macros,
                        literals)
    return LatexReader(table, V)


DEFINITIONS = [
    {"type": "definition", "id": "sign", "symbol": r"\delta_k", "kind": "input-parameter",
     "domain": r"\{-1, 1\}"},
    {"type": "definition", "id": "allele-frequency", "symbol": "p_k", "kind": "input-parameter",
     "domain": "(0,1)"},
    {"type": "definition", "id": "effect-size", "symbol": r"\beta_k",
     "kind": "input-parameter", "domain": r"\mathbb{R}"},
    {"type": "definition", "id": "phenotype", "symbol": "y_i", "kind": "model-variable"},
]

PREMISE_CLAIMS = [
    {"id": "eq:additive-pheno-g", "category": "S-eq",
     "tex": r"g_i \;:=\; f_g(\Ginfo_i) - \E\big[f_g(\Ginfo_i)\big]"},
    {"id": "Biallelic", "category": "S-dom", "domain": r"G_{ik}^{(u)} \in \{0,1\}"},
    {"id": "eq:additivity", "aliases": ["Additivity"], "category": "S-eq",
     "tex": r"f_g(\Ginfo_i) \;=\; \sum_{k=1}^{M} f_g^{(k)}(G_{ik}^{(m)},G_{ik}^{(p)})"},
    {"id": "eq:genotype", "tex": r"G_{ik} \;:=\; G_{ik}^{(m)} + G_{ik}^{(p)}"},
    {"id": "eq:linearity", "aliases": "Linearity", "category": "S-eq",
     "tex": r"f_g^{(k)}\big(G_{ik}^{(m)}, G_{ik}^{(p)}\big) \;=\; \beta_k\, G_{ik} ."},
    {"id": "eq:allele-freq", "category": "P-in",
     "tex": r"\E[G_{ik}^{(u)}] \;=\; p_k \qquad \text{for } u \in \{m, p\}"},
    {"id": "q-def", "tex": r"q_k := 1 - p_k"},
    {"id": "eq:centered", "parts": ["eq:centered-allele", "eq:centered-genotype"]},
    {"id": "eq:centered-allele",
     "tex": r"x_{ik}^{(u)} \;&:=\; G_{ik}^{(u)} - p_k \label{eq:centered-allele}"},
    {"id": "eq:centered-genotype",
     "tex": r"x_{ik} \;&:=\; x_{ik}^{(m)} + x_{ik}^{(p)} \;=\; G_{ik} - 2 p_k "
            r"\label{eq:centered-genotype}"},
    {"id": "eq:standardized",
     "tex": [r"\tilde{x}_{ik}^{(u)} \;:=\; \frac{x_{ik}^{(u)}}{\sqrt{2 p_k q_k}}",
             r"\tilde{x}_{ik} \;:=\; \frac{x_{ik}}{\sqrt{2 p_k q_k}}"]},
    {"id": "eq:standardized-effect", "tex": r"\tilde{\beta}_k \;:=\; \beta_k \sqrt{2 p_k q_k}"},
    {"id": "eq:effect-size-function", "category": "S-eq",
     "tex": r"\beta_k \;:=\; \delta_k \sqrt{\fbeta(\Binfo_k)}"},
    {"id": "Effects-sign", "category": "S-law", "over": "variants",
     "independent": r"\delta_k ; \Binfo_k", "tex": r"\E[\delta_k] = 0",
     "note": "provisional id"},
]

IDENTITIES = [
    {"id": "genotype-mean", "category": "R-mom", "follows": "identity",
     "dependson": "eq:genotype, eq:allele-freq", "tex": r"\E[G_{ik}] = 2 p_k"},
    {"id": "allele-var", "category": "R-mom", "follows": "identity",
     "dependson": ["Biallelic", "eq:allele-freq"], "tex": r"\Var[G_{ik}^{(u)}] = p_k q_k"},
    {"id": "centered-mean", "follows": "identity", "dependson": ["eq:centered", "eq:allele-freq"],
     "tex": r"\E[x_{ik}^{(u)}] = \E[x_{ik}] = 0"},
    {"id": "centered-var", "follows": "identity",
     "dependson": ["eq:centered-allele", "allele-var"], "tex": r"\Var[x_{ik}^{(u)}] = p_k q_k"},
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
         "via": "eq:standardized, eq:standardized-effect"}]},
    {"id": "Effects-first-moment-zero", "category": "P-meas", "over": "variants",
     "restates": ["Effects-sign"], "dependson": ["eq:effect-size-function"],
     "tex": r"\E[\beta_k] \;=\; 0 ."},
    {"id": "effect-size-square", "follows": "identity", "dependson": "eq:effect-size-function",
     "tex": r"\beta^2_k \;=\; \fbeta(\Binfo_k)"},
    {"id": "eq:var-x", "follows": "identity", "approximate": "true", "dependson": "eq:centered",
     "tex": r"\Var[x_{ik}] \approx 2 p_k q_k"},
    {"id": "Effects-env-constant", "category": "Q",
     "restates": "eq:additive-pheno-g, Linearity"},
]

ITEMS = DEFINITIONS + PREMISE_CLAIMS + IDENTITIES


@pytest.fixture(scope="module")
def built(V, parse):
    R = Registry(V)
    warnings = premises_from_extractor(ITEMS, parse, R)
    return R, warnings


@pytest.fixture(scope="module")
def results(built, parse):
    R, _ = built
    checker = Checker(R)
    return {it.id: checker.check(it) for it in items_from_extractor(ITEMS, parse)}


# -- domains ------------------------------------------------------------------------------------

@pytest.mark.parametrize("tex, kind, extra", [
    (r"{\{0,1\}}", "finite", {"values": (0, 1)}),
    (r"\{-1, 1\}", "finite", {"values": (-1, 1)}),
    (r"\{0, 1, 2\}", "finite", {"values": (0, 1, 2)}),
    (r"\{\tfrac12, 1\}", "finite", {"values": (sp.Rational(1, 2), 1)}),
    ("(0,1)", "interval", {"lo": 0.0, "hi": 1.0}),
    (r"[0, \infty)", "interval", {"lo": 0.0, "hi": math.inf}),
    (r"\mathbb{R}", "real", {}),
    (r"\R", "real", {}),
    (r"\mathbb{R}_{>0}", "interval", {"lo": 0.0, "hi": math.inf}),
    (r"\mathbb{Z}_{>0}", "integer", {"lo": 1}),
    (r"\mathcal{B}", "unknown", {}),
])
def test_domains_parse_from_latex(tex, kind, extra):
    parts = parse_domain(tex)
    assert parts["kind"] == kind
    for key, value in extra.items():
        assert parts[key] == value


def test_membership_names_the_variable():
    assert split_membership(r"G^{(u)}_{ik} \in \{0,1\}") == ("G^{(u)}_{ik}", r"\{0,1\}")
    assert split_membership(r"\{0,1\}") == (None, r"\{0,1\}")


def test_finite_domains_reduce_powers_and_others_do_not():
    t = sp.Symbol("t")
    assert Domain("G", r"\{0,1,2\}").reduce_power(t, 3) == 3 * t ** 2 - 2 * t
    assert Domain("d", r"\{-1,1\}").reduce_power(t, 4) == 1
    assert Domain("p", "(0,1)").reduce_power(t, 2) is None
    assert Domain("G", r"\{0,1\}").reduce_power(t, 1) is None


def test_domains_steer_the_numeric_samples():
    rng = random.Random(1)
    assert all(0 < Domain("p", "(0,1)").sample(rng) < 1 for _ in range(50))
    assert {Domain("d", r"\{-1,1\}").sample(rng) for _ in range(50)} == {-1.0, 1.0}
    assert Domain("b", r"\mathcal{B}").sample(rng) is None


# -- function applications ----------------------------------------------------------------------

def test_function_applications_parse_in_every_spelling(parse, V):
    i, k = V.index("i"), V.index("k")
    want = V.obj("f_g_site")(k, V("G_allele", "m", i, k), V("G_allele", "p", i, k))
    for tex in (r"f_g^{(k)}(G_{ik}^{(m)}, G_{ik}^{(p)})",
                r"f^{(k)}_g\big(G_{ik}^{(m)},G_{ik}^{(p)}\big)",
                r"f_{g}^{(k)}\left(G_{ik}^{(m)}, G_{ik}^{(p)}\right)"):
        assert parse.expression(tex) == want, tex
    l = V.index("l")
    assert parse.expression(r"f_g^{(l)}(G_{il}^{(m)}, G_{il}^{(p)})") == \
        V.obj("f_g_site")(l, V("G_allele", "m", i, l), V("G_allele", "p", i, l))


def test_nested_and_macro_heads(parse, V):
    k = V.index("k")
    f = V.obj("f_beta")(V("B_info", k))
    assert parse.expression(r"\delta_k \sqrt{\fbeta(\Binfo_k)}") == V("delta", k) * sp.sqrt(f)
    assert parse.expression(r"f_\beta^{(y)}(\Binfo_k)") == f          # the macro expanded
    inner = parse.expression(r"\E\big[f_g(\Ginfo_i)\big]")
    assert inner == E(V.obj("f_g")(V("G_info", V.index("i"))), INDIVIDUALS)


def test_a_product_against_a_parenthesis_is_still_a_product(parse, V):
    i, k = V.index("i"), V.index("k")
    got = parse.expression(r"f_g(\Ginfo_i) + \beta_k \big(G_{ik} - 2p_k\big)")
    assert got == V.obj("f_g")(V("G_info", i)) + V("beta", k) * (V("G", i, k) - 2 * V("p", k))
    assert _space_scripts(r"\beta_k(x)") == r"\beta_k (x)"
    assert _space_scripts(r"\IBD(x)") == r"\IBD(x)"


def test_unreadable_applications_say_why(parse):
    sides, _ = parse(r"g_i = f_g(\Ginfo_i")
    assert sides[1][0] is None and "unbalanced" in sides[1][1]
    sides, _ = parse(r"g_i = f_g(\nosuchthing_i)")
    assert sides[0][1] == "" and "f_g" in sides[1][1]
    with pytest.raises(AdapterError):
        parse.expression(r"p_k = q_k")


# -- premises from extractor items ----------------------------------------------------------------

def test_premises_from_items_register_cleanly(built):
    R, warnings = built
    assert warnings == []
    for pid in ("sign", "allele-frequency", "eq:additive-pheno-g", "Biallelic", "eq:additivity",
                "eq:genotype", "eq:linearity", "eq:allele-freq", "q-def", "eq:centered-allele",
                "eq:centered-genotype", "eq:standardized", "eq:standardized-effect",
                "eq:effect-size-function", "Effects-sign", "genotype-mean", "centered-mean"):
        assert pid in R, pid
    assert "phenotype" not in R                      # a definition with no domain adds nothing
    assert R.canonical(["Additivity", "Linearity"]) == {"eq:additivity", "eq:linearity"}
    assert R.canonical(["eq:centered"]) == {"eq:centered-allele", "eq:centered-genotype"}


def test_premise_kinds_follow_category_and_math(built):
    R, _ = built
    kinds = {pid: R.premises[pid].kind for pid in
             ("sign", "eq:genotype", "q-def", "eq:additive-pheno-g", "eq:allele-freq",
              "Biallelic", "genotype-mean", "Effects-first-moment-zero")}
    assert kinds == {"sign": "definition", "eq:genotype": "definition", "q-def": "definition",
                     "eq:additive-pheno-g": "structural", "eq:allele-freq": "assumption",
                     "Biallelic": "structural", "genotype-mean": "result",
                     "Effects-first-moment-zero": "assumption"}


def test_domains_and_independences_come_from_the_keys(built):
    R, _ = built
    (d,) = R.premises["Biallelic"].domains
    assert (d.family, d.values) == ("G_allele", (0, 1))
    (d,) = R.premises["sign"].domains
    assert (d.family, d.values) == ("delta", (-1, 1))
    (ind,) = R.premises["Effects-sign"].independences
    assert ind.groups == (frozenset({"delta"}), frozenset({"B_info"})) and ind.over == "variants"
    assert R.domains()["p"].kind == "interval"


def test_definition_chain_contributes_only_its_definition(built, V):
    R, _ = built
    (rule,) = R.premises["eq:centered-genotype"].rules
    assert rule.apply(V("x", "i", "k")) == V("x_allele", "m", "i", "k") + \
        V("x_allele", "p", "i", "k")
    assert len(R.premises["eq:standardized"].rules) == 2


def test_moment_facts_rewrite_from_the_moment(built, V):
    R, _ = built
    (rule,) = R.premises["eq:allele-freq"].rules
    assert rule.apply(E(V("G_allele", "m", "j", "l"), INDIVIDUALS)) == V("p", "l")
    (rule,) = R.premises["Effects-sign"].rules
    assert rule.apply(E(V("delta", "l"), VARIANTS)) == 0


@pytest.mark.parametrize("item, message", [
    ({"id": "a", "domain": r"\{0,1\}"}, "must name its variable"),
    ({"id": "b", "over": "variants", "independent": r"\delta_k"}, "at least two members"),
    ({"id": "c", "category": "S-eq", "tex": r"x_{ik}^{(m)} + x_{ik}^{(p)} = G_{ik} - 2 p_k"},
     "cannot orient"),
    ({"id": "d", "category": "S-eq", "tex": r"p_k = \nosuchthing"}, "cannot read its math"),
    ({"type": "definition", "id": "e", "domain": "(0,1)"}, "needs the definition's symbol"),
    ({"id": "f", "category": "S-eq", "tex": r"p_k \le q_k"}, "not an equation premise"),
])
def test_premise_problems_become_warnings(V, parse, item, message):
    R = Registry(V)
    warnings = premises_from_extractor([item], parse, R)
    assert len(warnings) == 1 and message in warnings[0], warnings


def test_equation_orients_from_its_single_node_side(V, parse):
    R = Registry(V)
    item = {"id": "c", "category": "S-eq", "tex": r"x_{ik}^{(m)} + x_{ik}^{(p)} = G_{ik}"}
    assert premises_from_extractor([item], parse, R) == []
    (rule,) = R.premises["c"].rules
    assert rule.apply(V("G", "j", "l")) == V("x_allele", "m", "j", "l") + \
        V("x_allele", "p", "j", "l")


def test_rule_sums_get_fresh_bound_indices(built):
    R, _ = built
    (rule,) = R.premises["eq:additivity"].rules
    (s,) = rule.rhs.atoms(sp.Sum)
    assert isinstance(s.limits[0][0], sp.Dummy)


# -- checking the items ---------------------------------------------------------------------------

def test_every_identity_verifies_from_the_items_alone(results):
    for rid in ("genotype-mean", "allele-var", "centered-mean", "centered-var",
                "standardized-allele-var", "eq:genetic-value", "Effects-first-moment-zero",
                "effect-size-square"):
        assert results[rid].status == "verified", results[rid].summary()


def test_genetic_value_line_one_now_reads_and_verifies(results):
    steps = {r.step.id: r for r in results["eq:genetic-value"].steps}
    assert steps["eq:genetic-value/1.1"].status == "verified"
    assert set(steps["eq:genetic-value/1.2"].used) == {"Additivity", "Linearity",
                                                       "genotype-mean"}
    assert results["eq:genetic-value"].warnings == ()


def test_items_and_hand_encoding_agree(results, V):
    hand = {r.step.id if hasattr(r, "step") else r.display.id: r.status
            for r in Checker(rc.registry(V)).check_all(rc.worked_items(V))}
    for rid, status in hand.items():
        if rid in results:
            assert results[rid].status == status, rid


def test_approximate_claim_is_not_checkable(results):
    r = results["eq:var-x"]
    assert r.status == "not_checkable" and "approximation" in r.reason


def test_restated_item_cites_what_it_restates(results):
    r = results["Effects-first-moment-zero"]
    assert r.step.restates == ("Effects-sign",)
    assert set(r.step.cites) == {"eq:effect-size-function", "Effects-sign"}
    assert set(r.used) == {"eq:effect-size-function", "Effects-sign"}
    assert "restates Effects-sign" in r.summary()
    assert r.to_dict()["restates"] == ["Effects-sign"]


def test_restated_item_without_a_formula_is_not_checkable(results):
    r = results["Effects-env-constant"]
    assert r.status == "not_checkable" and "no formula" in r.reason
    assert r.step.restates == ("eq:additive-pheno-g", "Linearity")


def test_definition_domain_needs_no_citation(results):
    r = results["effect-size-square"]
    assert r.implicit == ("sign",)


def test_over_citation_warns_for_a_step(built, parse):
    R, _ = built
    item = dict(IDENTITIES[1], dependson=["Biallelic", "eq:allele-freq", "eq:genotype"])
    (step,) = items_from_extractor([item], parse)
    r = Checker(R).check(step)
    assert r.status == "verified"
    assert r.warnings == ("cited but not needed: eq:genotype",)
    assert "warning: cited but not needed: eq:genotype" in r.summary()
    assert r.to_dict()["warnings"] == ["cited but not needed: eq:genotype"]


def test_over_citation_warns_per_display_line(built, parse):
    R, _ = built
    lines = [dict(line) for line in IDENTITIES[5]["lines"]]
    lines[1]["via"] = ["eq:centered-genotype", "Biallelic"]
    item = dict(IDENTITIES[5], lines=lines)
    (display,) = items_from_extractor([item], parse)
    r = Checker(R).check(display)
    assert r.status == "verified"
    assert r.warnings == ("line 2: cited but not needed: Biallelic",)
    assert all(not s.warnings for s in r.steps)
    assert json.dumps(r.to_dict())


def test_unencoded_citation_warns(built, V):
    R, _ = built
    r = Checker(R).check_step(Step("s", E(V("G", "i", "k"), INDIVIDUALS), 2 * V("p", "k"),
                                   cites=("genotype-mean", "not-encoded")))
    assert r.status == "verified" and r.warnings == ("cited but not encoded: not-encoded",)


def test_draws_is_an_averaging_context(V, parse):
    assert over_symbol("draws") == DRAWS
    assert str(Var(V("beta", "k"), DRAWS)) == "Var_draws[beta[k]]"
    reader = ExprReader(V, "draws")
    from popstatgensim.checks.core import expr as X
    assert reader(X.Stat("mean", (X.Sym("beta", (("k", "k"),)),))) == E(V("beta", "k"), DRAWS)
    sides, _ = parse(r"\E[\beta_k] = 0", "draws")
    assert sides[0][0] == E(V("beta", "k"), DRAWS)
