"""Tests of the LaTeX-subset front end, with the psgw acceptance fixture of task C2."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from helpers.psgw_doc import real_tex_text

from popstatgensim.checks.core.expr import (Labeled, Sum, Sym, evaluate, from_json, parse,
                                            to_json, to_text)
from popstatgensim.checks.core.latex import (LatexError, MacroTable, SymbolTable, lex,
                                             parse_chain, parse_latex, parse_sides)

yaml = pytest.importorskip("yaml")

FIXTURES = Path(__file__).parent / "fixtures"
REPO = Path(__file__).parents[2]
PSGW = Path("/n/groups/price/nuno/popstatgenwriteups")


def _load_table() -> SymbolTable:
    raw = yaml.safe_load((FIXTURES / "psgw_symbols.yaml").read_text())
    literals = next(e["literals"] for e in raw if "literals" in e)
    macros = MacroTable.from_sty((FIXTURES / "psgw_macros.sty").read_text())
    return SymbolTable([e for e in raw if "literals" not in e], macros, literals)


TABLE = _load_table()
RESULTS = yaml.safe_load((FIXTURES / "psgw_results.yaml").read_text())


def sides(src: str) -> list[str]:
    return [to_text(t) for t in parse_chain(src, TABLE).sides]


# -- the acceptance fixture ------------------------------------------------------------------

def test_fixture_size_and_documentation():
    inventory_ids = {re.match(r"R\d+", e["id"]).group() for e in RESULTS
                     if e.get("source", "inventory") == "inventory"}
    assert len(inventory_ids) >= 30
    for e in RESULTS:
        if any(x != "ok" for x in e["expect"]):
            assert e.get("why"), f"{e['id']}: an expected failure needs its reason"


@pytest.mark.parametrize("entry", RESULTS, ids=[e["id"] for e in RESULTS])
def test_fixture_outcomes(entry):
    results, relations, _ = parse_sides(entry["latex"], TABLE)
    got = ["ok" if r.tree is not None else r.error.reason for r in results]
    assert got == entry["expect"], [str(r.error) for r in results if r.error]
    assert len(relations) == len(results) - 1
    for r in results:
        if r.tree is not None:      # every tree survives both serializations
            assert from_json(to_json(r.tree)) == r.tree
            assert parse(to_text(r.tree)) == r.tree


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_fixture_quotes_the_inventory_verbatim():
    inventory = (REPO / "docs/integration/psgw_v2_inventory.md").read_text()
    for e in RESULTS:
        if e.get("source", "inventory") == "inventory":
            # the inventory is a Markdown table, which escapes | as \|
            assert e["latex"].replace("|", "\\|") in inventory, e["id"]


def test_fixture_quotes_the_tex_verbatim():
    # the pinned commit's text (helpers/psgw_doc.py), not the live checkout, which moves
    tex = _norm(real_tex_text())
    for e in RESULTS:
        if e.get("source") == "tex":
            assert _norm(e["latex"]) in tex, e["id"]
        elif e.get("source") == "tex-excerpt":
            for piece in re.split(r"\\;=\\;|\s=\s", e["latex"]):
                assert _norm(piece) in tex, (e["id"], piece)


@pytest.mark.skipif(not (PSGW / "tex/macros.sty").exists(),
                    reason="popstatgenwriteups is not on this machine")
def test_macro_fixture_matches_the_document():
    real = MacroTable.from_sty((PSGW / "tex/macros.sty").read_text())
    copy = MacroTable.from_sty((FIXTURES / "psgw_macros.sty").read_text())
    assert real.macros.keys() == copy.macros.keys()
    for name, macro in real.macros.items():
        assert [t.text for t in macro.body] == [t.text for t in copy.macros[name].body], name


# -- exact trees ------------------------------------------------------------------------------

EXACT = {
    "R60": ["rho_g[t=t]", "rho_y*(V_A[t=t]/V_Y[t=t])", "rho_y*h2[t=t]"],
    "R57": ["gamma[t=t, k=k]",
            "beta[k=k] + (1/(p[k=k]*q[k=k]))*(sum_over(l, beta[k=l]*D_gametic[t=t, k=k, l=l]; "
            "over=site, excluding=k) + sum_over(l, beta[k=l]*D_nongametic[t=t, k=k, l=l]; "
            "over=site))"],
    "R34": ["mean(y[i=i]*y[i=j] | X_matrix, beta_vector)",
            "mean(g[i=i]*g[i=j] | X_matrix, beta_vector)",
            "sum_over(k, sum_over(k', beta[k=k]*beta[k=k']*x[i=i, k=k]*x[i=j, k=k']; over=site); "
            "over=site)"],
    "R25b": ["d_deg[i=i, j=j]", "-log2(Theta_hat[i=i, j=j]) + -1", "-log2(pi_hat[i=i, j=j])"],
    "R61": ["var(x_perp_allele[u=u, t=t+1, i=i, k=k])",
            "(1/2)*(p[k=k]*q[k=k] - D_nongametic[t=t, k=k, l=k])"],
    "R62a": ["var(x_perp[t=t+1, i=i, k=k])", "p[k=k]*q[k=k] - D_nongametic[t=t, k=k, l=k]"],
    "R62b": ["cov(x_perp_allele[u=m, i=i, k=k], x_perp_allele[u=p, i=i, k=k])", "0"],
    "R18": ["f_hat[i=i]", "mean(f[i=i] | P_info)", "Theta_uv_hat[u=m, v=p, i=i, j=i]",
            "Theta_hat[i=m(i), j=p(i)]"],
    "R8": ["mean(x_allele[u=u, i=i, k=k] | x_allele[u=m, i=u(i), k=k], "
           "x_allele[u=p, i=u(i), k=k])", "(1/2)*x[i=u(i), k=k]"],
    "R9": ["x_perp_allele[u=u, i=i, k=k]",
           "(T[u=u, i=i, k=k] - 1/2)*(x_allele[u=m, i=u(i), k=k] - x_allele[u=p, i=u(i), k=k])"],
    "R17": ["Theta_hat[i=i, j=j]", "mean(Theta[i=i, j=j] | P_info)",
            "(1/4)*sum_over(u, sum_over(v, Theta_uv_hat[u=u, v=v, i=i, j=j]; over=origin); "
            "over=origin)"],
    "R52": ["cov(x[i=m, k=k], x[i=p, k=l])",
            "(4*p[k=k]*q[k=k]*p[k=l]*q[k=l]*beta[k=k]*beta[k=l]*rho_y)/V_Y0", "0"],
    "R63": ["cov(g[i=o], g[i=m])", "(1/2)*V_A + ((1/2)*rho_y*V_A**2)/V_Y"],
    "R5": ["d_lin[i=i, j=j]", "abs(t_birth[i=i] - t_birth[i=j])"],
    "R14a": ["f[i=i]", "2*Theta[i=i, j=i] + -1",
             "(1/M)*sum_over(k, Theta_uv[u=m, v=p, i=i, j=i, k=k]; over=site)"],
    "R30b": ["mean(Theta_uv[u=u, v=v, i=i, j=j, k=k])", "1/(2*N_e)"],
    "R31a": ["var(x[i=i, k=k])", "2*p[k=k]*q[k=k]*(1 + 1/(2*N_e))", "2*p[k=k]*q[k=k]"],
    "R36": ["mean(g[i=i]*g[i=j] | X_matrix)",
            "sum_over(k, mean(beta[k=k]**2 | p[k=k])*x[i=i, k=k]*x[i=j, k=k]; over=site)",
            "sigma2_beta*sum_over(k, (2*p[k=k]*q[k=k])**alpha*x[i=i, k=k]*x[i=j, k=k]; "
            "over=site)"],
    "R40b": ["var(V_A | X_matrix)/mean(V_A | X_matrix)**2", "(kappa + -3 + 2*mean_ld_score)/M"],
    "R48": ["corr(y[i=m], y[i=p])", "rho_y"],
    "R32": ["(n_mating_pool + -1)**-1"],
}


@pytest.mark.parametrize("rid", sorted(EXACT))
def test_exact_trees(rid):
    entry = next(e for e in RESULTS if e["id"] == rid)
    assert sides(entry["latex"]) == EXACT[rid]


def test_relations_and_qualifiers():
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R30a")["latex"], TABLE)
    assert chain.relations == ["=", "=", "≈"]
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R33b")["latex"], TABLE)
    assert chain.qualifier == "(i \\neq j)"
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R16")["latex"], TABLE)
    assert chain.relations == [":=", "="]
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R52")["latex"], TABLE)
    assert chain.relations == ["=", "!="]


def test_sum_nodes_follow_the_contract():
    tree = parse_latex(r"\sum_{l \neq k} \beta_l D^{(t)}_{kl}", TABLE)
    assert to_json(tree) == {
        "type": "sum", "index": "l", "over": "site", "lower": None, "upper": None,
        "excluding": "k", "body": {"type": "op", "op": "mul", "args": [
            {"type": "sym", "name": "beta", "indices": {"k": "l"}},
            {"type": "sym", "name": "D_gametic", "indices": {"t": "t", "k": "k", "l": "l"}}]}}
    # \sum_{k=1}^{M}: M is declared with size_of: site, so the bounds are the whole set
    tree = parse_latex(r"\sum_{k=1}^{M} \beta_k", TABLE)
    assert isinstance(tree, Sum) and tree.lower is None and tree.upper is None
    assert tree.over == "site"


# -- numeric agreement with direct computations ----------------------------------------------

def _site_env(rng, n=5, m=7):
    p = rng.uniform(0.1, 0.9, m)
    beta = rng.normal(size=m)
    x = rng.integers(0, 3, size=(n, m)) - 2 * p
    return {"p": Labeled(p, ["k"]), "q": Labeled(1 - p, ["k"]), "beta": Labeled(beta, ["k"]),
            "x": Labeled(x, ["i", "k"]),
            "beta_std": Labeled(beta * np.sqrt(2 * p * (1 - p)), ["k"]),
            "x_std": Labeled(x / np.sqrt(2 * p * (1 - p)), ["i", "k"])}, p, beta, x


def test_genetic_value_sides_agree():
    env, p, beta, x = _site_env(np.random.default_rng(3))
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R3")["latex"], TABLE)
    g1, g2 = (evaluate(s, env) for s in chain.sides[1:])
    np.testing.assert_allclose(g1.values, x @ beta)
    np.testing.assert_allclose(g2.values, x @ beta)


def test_gamma_lines_agree_only_when_the_gametic_diagonal_is_pq():
    """eq:gamma-from-D, lines 2 and 3: equal exactly when D_kk = p_k q_k."""
    rng = np.random.default_rng(4)
    env, p, beta, _ = _site_env(rng)
    m = p.size
    D = rng.normal(size=(m, m)) * 0.01
    np.fill_diagonal(D, p * (1 - p))
    env["D_gametic"] = Labeled(D, ["k", "l"])
    env["D_nongametic"] = Labeled(rng.normal(size=(m, m)) * 0.01, ["k", "l"])
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R57-tex")["latex"], TABLE)
    line2, line3 = (evaluate(s, env) for s in chain.sides[2:4])
    np.testing.assert_allclose(line2.values, line3.values)
    expect = (D + env["D_nongametic"].values) @ beta / (p * (1 - p))
    np.testing.assert_allclose(line2.values, expect)
    D[0, 0] += 0.05                     # a wrong diagonal must break the identity
    env["D_gametic"] = Labeled(D, ["k", "l"])
    line2, line3 = (evaluate(s, env) for s in chain.sides[2:4])
    assert not np.allclose(line2.values, line3.values)


def test_mate_covariance_sum_identity():
    """The sum over M^2 variant pairs of result 3 equals (V_A0)^2 rho_y / V_Y0."""
    env, p, beta, _ = _site_env(np.random.default_rng(5))
    va0 = float(np.sum(2 * p * (1 - p) * beta ** 2))
    env.update({"rho_y": 0.3, "V_Y0": 2.0, "V_A0": va0})
    chain = parse_chain(next(e for e in RESULTS if e["id"] == "R54-tex")["latex"], TABLE)
    values = [evaluate(s, env).item() for s in chain.sides]
    np.testing.assert_allclose(values, [va0 ** 2 * 0.3 / 2.0] * 3)


def test_moments_and_conditioning_are_leaves():
    tree = parse_latex(r"\rho_y\,\frac{\VAt}{\VYt}", TABLE)
    env = {"rho_y": 0.5, "V_A": Labeled([1.0, 2.0], ["t"]), "V_Y": Labeled([2.0, 2.0], ["t"])}
    np.testing.assert_allclose(evaluate(tree, env).values, [0.25, 0.5])
    tree = parse_latex(r"\Corr[\,y_m, y_p\,]", TABLE)
    assert evaluate(tree, {"corr(y[i=m], y[i=p])": 0.2}).item() == 0.2


# -- macros -----------------------------------------------------------------------------------

def test_macro_table_reads_definitions():
    sty = r"""
    \newcommand{\VAo}{V_A^{(0)}}   % a comment
    \renewcommand{\B}[1]{\mathbf{#1}}
    \newcommand\pair[2][i]{(#1, #2)}
    \DeclareMathOperator*{\argmin}{arg\,min}
    """
    m = MacroTable.from_sty(sty)
    assert {"\\VAo", "\\B", "\\pair", "\\argmin"} <= set(m.macros)

    def text(src: str) -> str:
        return "".join(t.text for t in m.expand(lex(src)))
    assert text(r"\VAo") == "V_A^{(0)}"
    assert text(r"\B{F}") == r"\mathbf{F}"
    assert text(r"\pair{j}") == "(i,j)"
    assert text(r"\pair[k]{j}") == "(k,j)"


def test_macros_make_templates_and_text_agree():
    t = SymbolTable([{"tex": r"\VAt", "id": "V_A", "indices": {"t": "generation"}},
                     {"tex": r"\VAo", "id": "V_A0"}],
                    MacroTable({"\\VAt": "V_A^{(t)}", "\\VAo": "V_A^{(0)}"}))
    assert parse_latex(r"V_A^{(t)}", t) == Sym("V_A", (("t", "t"),))
    assert parse_latex(r"\VAt", t) == Sym("V_A", (("t", "t"),))
    assert parse_latex(r"V_A^{(0)}", t) == Sym("V_A0")              # the exact template wins
    assert parse_latex(r"V_A^{(3)}", t) == Sym("V_A", (("t", "3"),))
    with pytest.raises(LatexError):                                  # no macro table
        parse_latex(r"\VAt", SymbolTable([{"tex": "V_A^{(t)}", "id": "V_A",
                                           "indices": {"t": "generation"}}]))


def test_runaway_macro_is_an_error():
    with pytest.raises(LatexError):
        parse_latex(r"\loop", SymbolTable([], MacroTable({"\\loop": r"\loop x"})))


# -- what the subset rejects, and why ---------------------------------------------------------

@pytest.mark.parametrize("src, reason, fragment", [
    (r"\beta_k + \zeta_k", "undeclared-symbol", r"\zeta_{k}"),
    (r"\VAo \cdots", "unsupported", "elision"),
    (r"p_k \text{ for all } k", "unsupported", "prose"),
    (r"\rho_y / V_E \VAo", "ambiguous", "juxtaposed after '/'"),
    (r"p_k(q_k)", "ambiguous", "function application"),
    (r"\begin{cases} 1 & p_k \end{cases}", "unsupported", "environment cases"),
    (r"\sum_{k=2}^{M} \beta_k", "unsupported", "partial range"),
    (r"\sum_{z} \beta_z", "unsupported", "not a declared index letter"),
    (r"\sum_{i} x_{u(i),k}", "unsupported", "index expression"),
    (r"\sum_{k} \rho_y", "unsupported", "does not occur"),
    (r"\Cov[g_i]", "syntax", "takes 2"),
    (r"\E[g_i \mid g_j \mid g_k]", "unsupported", "two conditioning"),
    (r"\log_3 p_k", "unsupported", "base"),
    (r"\big(p_k", "syntax", "unclosed"),
    (r"(p_k]", "syntax", "mismatched"),
    (r"x^{\perp}", "undeclared-symbol", ""),
    (r"\beta_{k+1}", "undeclared-symbol", ""),     # offsets only for generations
    (r"\gamma^{(u)}_k", "undeclared-symbol", ""),  # an origin letter is not a generation
    (r"y_k", "undeclared-symbol", ""),             # k is a site letter, not an individual
    (r"\beta_k^{(t)}", "undeclared-symbol", ""),  # a parenthesized label is not a power
])
def test_rejections(src, reason, fragment):
    with pytest.raises(LatexError) as err:
        parse_latex(src, TABLE)
    assert err.value.reason == reason
    assert fragment in str(err.value)


def test_any_other_single_letter_may_name_an_individual_and_the_compiler_checks_it_is_bound():
    # design 5.8: the parse accepts the letter; "bound by for, declared in individuals, or an
    # accessor" is the compiler's rule (tests/checks/test_ensemble_claims.py)
    assert sides("y_q") == ["y[i=q]"]
    assert sides("y_{m(i)}") == ["y[i=m(i)]"]


def test_parent_index_expressions_nest():
    assert sides("y_{m(p(i))}") == ["y[i=m(p(i))]"]
    assert sides(r"x_{u(i),k}") == ["x[i=u(i), k=k]"]
    with pytest.raises(LatexError):
        parse_latex("y_{k(i)}", TABLE)          # k is a site letter, not an origin


def test_ambiguous_templates_are_reported():
    t = SymbolTable([{"tex": "a_{k}", "id": "one", "indices": {"k": "site"}},
                     {"tex": "a_{l}", "id": "two", "indices": {"l": "site"}}])
    with pytest.raises(LatexError) as err:
        parse_latex("a_k", t)
    assert err.value.reason == "ambiguous"


def test_symbol_table_validation():
    with pytest.raises(LatexError):
        SymbolTable([{"tex": "a_{k}", "id": "a", "indices": {"k": "planet"}}])
    with pytest.raises(LatexError):
        SymbolTable([{"tex": "a_{k}", "id": "a", "indices": {"k": "site"}},
                     {"tex": "b_{k}", "id": "a", "indices": {"k": "individual"}}])
    with pytest.raises(LatexError):
        SymbolTable([{"id": "a"}])


def test_display_markup_is_dropped():
    src = r"""\begin{equation}\label{eq:x}
    \begin{aligned}
        V_E \;&=\; \Var[e_i] \\[4pt]
        &\qquad\quad =\; \Var[e_i] .
    \end{aligned}
    \end{equation}"""
    chain = parse_chain(src, TABLE)
    assert [to_text(s) for s in chain.sides] == ["V_E", "var(e[i=i])", "var(e[i=i])"]
    assert chain.qualifier is None


# -- translation-update findings (design 5.8): site letters and whole-term sum templates --------------

SMALL = [
    {"tex": "p_{k}", "id": "p", "indices": {"k": "site"}},
    {"tex": "q_{k}", "id": "q", "indices": {"k": "site"}},
    {"tex": "\\beta_{k}", "id": "beta", "indices": {"k": "site"}},
    {"tex": "y_{j}", "id": "y", "indices": {"j": "individual"}},
    {"tex": "D^{(t)}_{k/l}", "id": "D", "indices": {"t": "generation", "k": "site", "l": "site"}},
    {"tex": "\\sum_{l} \\beta_l\\,D^{(t)}_{k/l}", "id": "Dbeta", "indices": {"t": "generation", "k": "site"}},
]


def test_a_letter_in_a_site_slot_is_a_site_whatever_it_is_elsewhere():
    """`j` is an individual placeholder of another template; in `p_j` it fills a site slot."""
    table = SymbolTable(SMALL)
    tree = parse_latex(r"\sum_j 2 p_j q_j", table)
    assert to_text(tree) == "sum_over(j, 2*p[k=j]*q[k=j]; over=site)"
    assert to_text(parse_latex(r"y_j", table)) == "y[j=j]"


def test_a_whole_term_template_with_a_sum_matches_inside_a_display():
    table = SymbolTable(SMALL)
    assert to_text(parse_latex(r"\sum_{l} \beta_l\,D^{(t+1)}_{k/l}", table)) == "Dbeta[t=t+1, k=k]"
    tree = parse_latex(r"\tfrac12 \sum_{l} \beta_l\,D^{(t)}_{k/l} + \beta_k", table)
    assert "Dbeta[t=t, k=k]" in to_text(tree) and "sum_over" not in to_text(tree)
    # a sum written otherwise is parsed as a sum
    assert to_text(parse_latex(r"\sum_{j} \beta_j\,D^{(t)}_{k/j}", table)).startswith("sum_over(j,")


# -- \perp: part of a symbol inside a superscript, the independence operator at top level ------

@pytest.mark.parametrize("src,text", [
    (r"x^{\perp(u)}_{ik}", "x_perp_allele[u=u, i=i, k=k]"),
    (r"x^{\perp}_{ik}", "x_perp[i=i, k=k]"),
    (r"g^{\perp}_i", "g_perp[i=i]"),
    (r"g^\perp_i", "g_perp[i=i]"),
    (r"g^{\perp}_{i} + g_i", "g_perp[i=i] + g[i=i]"),
])
def test_perp_in_a_superscript_is_part_of_the_symbol(src, text):
    assert sides(src) == [text]


@pytest.mark.parametrize("src", [r"p_k^{\perp}", r"p_k^\perp", r"\beta_k^{\perp(u)}"])
def test_perp_superscript_is_never_a_power(src):
    with pytest.raises(LatexError) as err:
        parse_latex(src, TABLE)
    assert err.value.reason == "undeclared-symbol"      # not p_k to the power \perp


@pytest.mark.parametrize("src", [r"g_i \perp e_i", r"x_{ik} \perp p_k", r"g^{\perp}_i \perp e_i"])
def test_top_level_perp_is_an_independence_statement(src):
    with pytest.raises(LatexError) as err:
        parse_latex(src, TABLE)
    assert err.value.reason == "unsupported"
    assert "independence statement" in str(err.value)
