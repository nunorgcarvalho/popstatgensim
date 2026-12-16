"""Tests of the expression tree: text parser, JSON form, formatting and evaluation."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from popstatgensim.checks.core import expr as E
from popstatgensim.checks.core.expr import (Call, ExprError, Labeled, Num, Op, Stat, Sym,
                                            evaluate, from_json, parse, to_json, to_text)

CORE = Path(E.__file__).parent

TEXT_EXAMPLES = [
    # from the design (sections 3, 4 and 5)
    "corr(y[i], y[j]; pairs=mates)",
    "var(x_m / sqrt(2*p*q); by=site)",
    "sum(2*p*q*beta**2; over=sites)",
    "sum(2*p*q*beta*gamma; over=sites)",
    "var(g - 0.5*g[mother] - 0.5*g[father])",
    "slope(x_m ~ x_m[mother] + x_p[mother]; by=site)",
    "mean(x_m * x_p; by=site)",
    "corr(g[i], e[j]; pairs=close_family+unrelated)",
    "rank_one_fit(values=[g, e, y]; pairs=mates)",
    "mean(x_m*x_p; by=site, where=Theta_uv == 0)",
    "p*q/(2*N_e)",
    "1/(2*N_e)",
    "var(g)/var(y)",
    "0.5",
    # the extensions
    "edu.g + 1",
    "x[i=m(i), k=k]",
    "mean(y[i]*y[j] | Theta[i=i, j=j]; pairs=random)",
    "sum_over(k, beta[k=k]*x[i=i, k=k]; over=site)",
    "sum_over(l, beta[k=l]*D[k=k, l=l]; over=site, excluding=k)",
    "sum_over(s, V_A[t=s]; over=generation, lower=1, upper=t)",
    "abs(a - b) + log2(c) - exp(-d) + log(e)",
    "-x**2 + a - (b - c)",
    "a/b/c",
    "a*(b/c)",
    "2**-1",
    "count(where=f > 0)",
    "quantile(y; q=0.9)",
]


@pytest.mark.parametrize("text", TEXT_EXAMPLES)
def test_text_and_json_round_trip(text):
    tree = parse(text)
    assert parse(to_text(tree)) == tree
    assert from_json(json.loads(json.dumps(to_json(tree)))) == tree


def test_shapes_follow_the_contract():
    tree = parse("corr(y[i], y[j]; pairs=mates)")
    assert to_json(tree) == {
        "type": "stat", "stat": "corr",
        "args": [{"type": "sym", "name": "y", "role": "i"},
                 {"type": "sym", "name": "y", "role": "j"}],
        "options": {"pairs": "mates"}}
    tree = parse("sum_over(l, beta[k=l]*D_gametic[k=k, l=l, t=t]; over=site, excluding=k)")
    assert to_json(tree) == {   # the contract's example
        "type": "sum", "index": "l", "over": "site", "lower": None, "upper": None,
        "excluding": "k", "body": {"type": "op", "op": "mul", "args": [
            {"type": "sym", "name": "beta", "indices": {"k": "l"}},
            {"type": "sym", "name": "D_gametic", "indices": {"k": "k", "l": "l", "t": "t"}}]}}
    assert to_json(parse("a - b")) == {"type": "op", "op": "add", "args": [
        {"type": "sym", "name": "a"},
        {"type": "op", "op": "neg", "args": [{"type": "sym", "name": "b"}]}]}


def test_operator_precedence():
    assert parse("a + b*c**d") == Op("add", (Sym("a"), Op("mul", (
        Sym("b"), Op("pow", (Sym("c"), Sym("d")))))))
    assert parse("-a**2") == Op("neg", (Op("pow", (Sym("a"), Num(2))),))
    assert parse("a**b**c") == Op("pow", (Sym("a"), Op("pow", (Sym("b"), Sym("c")))))
    assert parse("a/b*c") == Op("mul", (Op("div", (Sym("a"), Sym("b"))), Sym("c")))
    assert parse("-2") == Num(-2)


def test_options_and_kinds():
    tree = parse("var(x; by=site, sites=sample(500), symmetrize=false, n=3, where=Theta == 0)")
    assert isinstance(tree, Stat)
    opts = tree.option_map
    assert opts["by"] == "site" and opts["sites"] == "sample(500)"
    assert opts["symmetrize"] is False and opts["n"] == 3
    assert opts["where"] == Op("eq", (Sym("Theta"), Num(0)))
    assert isinstance(parse("N_e()"), Call)
    assert parse("slope(y ~ a + (b + c))").args == (Sym("y"), Sym("a"), Op("add", (Sym("b"), Sym("c"))))
    assert E.symbols(parse("corr(g[i], e[j]) + g")) == ["g", "e"]


@pytest.mark.parametrize("bad", [
    "", "a +", "var(", "foo(a | b)", "a b", "x[", "__import__('os')", "a; b", "sum_over(k)",
    "a @ b", "sum_over(k, x; bogus=1)",
])
def test_rejects_malformed_text(bad):
    with pytest.raises(ExprError):
        parse(bad)


@pytest.mark.parametrize("bad", [
    {"type": "num"},
    {"type": "num", "value": "1"},
    {"type": "sym"},
    {"type": "op", "op": "sub", "args": [{"type": "num", "value": 1}, {"type": "num", "value": 1}]},
    {"type": "op", "op": "div", "args": [{"type": "num", "value": 1}]},
    {"type": "stat", "stat": "median", "args": [{"type": "sym", "name": "y"}]},
    {"type": "sum", "index": "k"},
    {"type": "matrix"},
    [1, 2],
])
def test_json_reader_is_strict_on_known_keys(bad):
    with pytest.raises(ExprError):
        from_json(bad)


def test_json_reader_is_lenient_on_extra_keys():
    node = from_json({"type": "sym", "name": "V_A", "indices": {"t": "t"}, "tex": "\\VAt"})
    assert node == Sym("V_A", (("t", "t"),))


def test_core_imports_only_stdlib_numpy_scipy_and_core():
    # scipy: judge.py takes the incomplete beta function from scipy.special (a package dependency).
    allowed = sys.stdlib_module_names | {"numpy", "scipy", "__future__"}
    for path in CORE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:          # relative import inside checks.core
                    continue
                names = [node.module.split(".")[0]]
            else:
                continue
            assert set(names) <= allowed, f"{path.name} imports {names}"


# -- evaluation ---------------------------------------------------------------------------

def test_sum_contracts_an_index():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 5))
    beta = rng.normal(size=5)
    env = {"x": Labeled(x, ["i", "k"]), "beta": Labeled(beta, ["k"]), "M": 5}
    g = evaluate(parse("sum_over(k, beta[k=k]*x[i=i, k=k]; over=site)"), env)
    assert g.dims == ("i",)
    np.testing.assert_allclose(g.values, x @ beta)


def test_outer_product_and_double_sum():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 4))
    beta = rng.normal(size=4)
    env = {"x": Labeled(x, ["i", "k"]), "beta": Labeled(beta, ["k"])}
    tree = parse("sum_over(k, sum_over(k', beta[k=k]*beta[k=k']*x[i=i, k=k]*x[i=j, k=k']))")
    out = evaluate(tree, env)
    assert set(out.dims) == {"i", "j"}
    g = x @ beta
    np.testing.assert_allclose(out.transpose(["i", "j"]).values, np.outer(g, g))


def test_excluding_and_diagonal():
    rng = np.random.default_rng(2)
    D = rng.normal(size=(4, 4))
    beta = rng.normal(size=4)
    env = {"D": Labeled(D, ["k", "l"]), "beta": Labeled(beta, ["k"])}
    out = evaluate(parse("sum_over(l, beta[k=l]*D[k=k, l=l]; excluding=k)"), env)
    expect = [sum(beta[l] * D[k, l] for l in range(4) if l != k) for k in range(4)]
    np.testing.assert_allclose(out.values, expect)
    diag = evaluate(parse("D[k=k, l=k]"), env)
    np.testing.assert_allclose(diag.values, np.diag(D))


def test_label_selection_alignment_and_scalars():
    va = Labeled([1.0, 2.0, 4.0], ["t"], {"t": [0, 1, 2]})
    vy = Labeled([4.0, 4.0], ["t"], {"t": [1, 2]})
    out = evaluate(parse("rho*V_A[t=t]/V_Y[t=t]"), {"V_A": va, "V_Y": vy, "rho": 0.5})
    np.testing.assert_array_equal(out.labels["t"], [1, 2])
    np.testing.assert_allclose(out.values, [0.25, 0.5])
    assert evaluate(parse("V_A[t=0]"), {"V_A": va}).item() == 1.0
    assert evaluate(parse("sqrt(4) + log2(8) - abs(-1) + exp(0) + log(1)"), {}).item() == 5.0


def test_leaves_by_text_key_or_callable():
    env = {"var(g)": 0.4, "var(y)": 1.0}
    assert evaluate(parse("var(g)/var(y)"), env).item() == pytest.approx(0.4)
    seen = []

    def resolve(node):
        seen.append(to_text(node))
        return 2.0
    assert evaluate(parse("corr(y[i], y[j]; pairs=mates)*h2"), resolve).item() == 4.0
    assert seen == ["corr(y[i], y[j]; pairs=mates)", "h2"]


@pytest.mark.parametrize("text, env", [
    ("missing", {}),
    ("var(g)", {"g": 1.0}),
    ("sum_over(k, b[k=k]; lower=1, upper=3)", {"b": Labeled(["a", "b"], ["k"], {"k": ["a", "b"]})}),
    ("sum_over(k, c)", {"c": 1.0}),
    ("x[i=m(i)]", {"x": Labeled([1.0], ["i"])}),
])
def test_evaluation_errors(text, env):
    with pytest.raises(ExprError):
        evaluate(parse(text), env)


def test_sum_without_index_uses_bounds():
    assert evaluate(parse("sum_over(s, c; over=generation, lower=1, upper=t)"),
                    {"c": 2.0, "t": 5}).item() == 10.0


def test_generation_bounds_are_inclusive_label_ranges():
    va = Labeled([1.0, 2.0, 4.0, 8.0], ["s"], {"s": [0, 1, 2, 3]})
    out = evaluate(parse("sum_over(s, V_A[t=s]; over=generation, lower=1, upper=2)"), {"V_A": Labeled(va.values, ["t"], {"t": [0, 1, 2, 3]})})
    assert out.item() == 6.0


@pytest.mark.parametrize("bad", [
    {"type": "sum", "index": "k", "over": "site", "lower": {"type": "num", "value": 1},
     "upper": None, "excluding": None, "body": {"type": "sym", "name": "b"}},
    {"type": "sum", "index": "k", "over": "planet", "lower": None, "upper": None,
     "excluding": None, "body": {"type": "sym", "name": "b"}},
    {"type": "sum", "index": "k", "lower": None, "upper": None, "excluding": "k",
     "body": {"type": "sym", "name": "b"}},
])
def test_sum_contract_violations(bad):
    with pytest.raises(ExprError):
        from_json(bad)


def test_align_large_partial_overlap_preserves_order_and_values():
    """PSGS-E11: hoisted set lookup in `Labeled.align` preserves exact label ordering and values."""
    la = np.arange(0, 4000, 2)
    lb = np.arange(1000, 5000, 2)[::-1]
    a = Labeled(la.astype(np.float64) * 3.0, ("site",), {"site": la})
    b = Labeled(lb.astype(np.float64) * 5.0, ("site",), {"site": lb})
    xa, xb, dims, labels = Labeled.align(a, b)
    want = np.arange(1000, 4000, 2)
    assert dims == ("site",)
    assert np.array_equal(labels["site"], want)
    assert np.array_equal(xa, want * 3.0)
    assert np.array_equal(xb, want * 5.0)
