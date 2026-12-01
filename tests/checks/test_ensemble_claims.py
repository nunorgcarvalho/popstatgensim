"""Design 5.8's rulings on claims, in the reader and the compiler: moments over an ensemble of
redraws (`replicate_level`, `centered`, per-level `replicates`), bound letters (`individuals`),
per-symbol `on`, and the `skip` entry. The synthetic document is extended with a few displays."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from popstatgensim.checks.core.compile import CompileError, Translation, compile_plan, sync
from popstatgensim.checks.core.plan import (Plan, Scenario, parse_generation, resolve_on)
from popstatgensim.checks.core.texdoc import TexDoc

pytest.importorskip("yaml")
from popstatgensim.checks.translation import evaluators, load_translation  # noqa: E402

SYN = Path(__file__).parent / "fixtures" / "synthetic"
TEX_TEXT = (SYN / "synthetic.tex").read_text()
BASE_T = load_translation(SYN / "translation")
EVAL = evaluators()


def items(d: dict) -> dict:
    return {i["label"]: i for i in d["items"]}


ANCHOR = "We define the centered phenotype:"


def display(label: str, latex: str) -> str:
    return f"\\begin{{equation}}\\label{{{label}}}\n  {latex}\n\\end{{equation}}\n"


def tex_with(*displays: str) -> TexDoc:
    assert TEX_TEXT.count(ANCHOR) == 1
    return TexDoc.from_text(TEX_TEXT.replace(ANCHOR, "".join(displays) + ANCHOR))


SYMBOLS = [
    {"tex": "A_{ij}", "id": "A", "indices": {"i": "individual", "j": "individual"}, "psgs": "A"},
    {"tex": "H_{ij}", "id": "H", "indices": {"i": "individual", "j": "individual"}, "psgs": "beta"},
    {"tex": "Q_{ij}", "id": "Q", "indices": {"i": "individual", "j": "individual"}, "psgs": "pi"},
    {"tex": "V_G", "id": "V_G", "psgs": "var(g)"},
]


def translation(*claims: dict, symbols=(), scenarios=None) -> Translation:
    t = copy.deepcopy(BASE_T)
    t.symbols += copy.deepcopy(SYMBOLS) + [dict(s) for s in symbols]
    t.claims += [dict(c) for c in claims]
    for k, v in (scenarios or {}).items():
        t.scenarios[k].update(v)
    return t


def centered(t: Translation, *ids: str) -> Translation:
    for e in t.symbols:
        if e["id"] in ids:
            e["centered"] = True
    return t


def errors(t: Translation, tex: TexDoc) -> str:
    return " | ".join(f.message for f in sync(t, tex).errors)


def claim(ident: str, label: str, lhs: str, rhs: str, **kw) -> dict:
    return {"id": ident, "label": label, "lhs": lhs, "rhs": rhs, "scenarios": ["rm"], **kw}


# -- relatives' letters (individuals) ----------------------------------------------------------------

PAIR = display("eq:pairvar", r"A_{mp} \;=\; A_{ij}")


def pair_claim(**kw) -> dict:
    return claim("pairvar", "eq:pairvar", "A_{mp}", "A_{ij}", **{"for": {"(i, j)": "all_pairs"}, **kw})


def test_an_individual_letter_that_nothing_binds_is_an_error_even_with_an_individual_literal():
    t = translation(pair_claim())
    assert t.literals["individual"] == ["m", "p", "o"]           # the table still lists them
    msg = errors(t, tex_with(PAIR))
    assert "the index letter 'm'" in msg and "neither bound by a sum nor a key of `for`" in msg
    assert "relative declared in the claim's `individuals`" in msg


def test_a_declared_relative_is_a_letter_and_is_carried_into_the_plan():
    t = translation(pair_claim(individuals={"m": "m(i)", "p": "p(i)"}))
    assert errors(t, tex_with(PAIR)) == ""
    d = compile_plan(t, tex_with(PAIR), **EVAL)
    assert items(d)["pairvar"]["options"]["individuals"] == {"m": "m(i)", "p": "p(i)"}


def test_a_relative_of_a_relative_and_an_origin_letter_accessor():
    t = translation(pair_claim(individuals={"m": "m(i)", "p": "p(m(i))"}))
    assert errors(t, tex_with(PAIR)) == ""
    t = translation(pair_claim(**{"for": {"(i, j)": "all_pairs", "u": "origins"}}, individuals={"m": "u(i)", "p": "p(i)"}))
    assert errors(t, tex_with(PAIR)) == ""


@pytest.mark.parametrize("individuals, fragment", [
    ({"m": "m(z)", "p": "p(i)"}, "neither an individual letter of `for` nor a relative declared before it"),
    ({"m": "i", "p": "p(i)"}, "not a relative of a unit letter"),
    ({"m": "q(i)", "p": "p(i)"}, "'q' is not an accessor"),
    ({"i": "m(i)", "m": "m(i)", "p": "p(i)"}, "already bound by `for`"),
    ({"m": "m(p)", "p": "p(i)"}, "neither an individual letter of `for` nor a relative declared before it"),
    ({"mm": "m(i)", "m": "m(i)", "p": "p(i)"}, "the key is one index letter"),
    (["m(i)"], "`individuals` maps a letter"),
])
def test_individuals_is_validated(individuals, fragment):
    t = translation(pair_claim(individuals=individuals))
    assert fragment in errors(t, tex_with(PAIR))


def test_a_letter_bound_by_for_is_a_unit_letter_whatever_it_is_called():
    d = display("eq:mo", r"A_{mo} \;=\; A_{mo}")
    t = translation(claim("mo", "eq:mo", "A_{mo}", "A_{mo}", **{"for": {"(m, o)": "all_pairs"}}))
    assert errors(t, tex_with(d)) == ""


def test_an_accessor_in_the_equation_needs_a_bound_argument():
    d = display("eq:acc", r"y_{m(i)} \;=\; y_i")
    t = translation(claim("acc", "eq:acc", "y_{m(i)}", "y_i", **{"for": {"i": "individuals"}}))
    assert errors(t, tex_with(d)) == ""
    t = translation(claim("acc", "eq:acc", "y_{m(i)}", "y_i", **{"for": {"j": "individuals"}}))
    assert "the index letter 'i'" in errors(t, tex_with(d))


def test_the_origin_literals_still_fill_origin_slots():
    t = translation(symbols=[{"tex": "z^{(u)}_{i}", "id": "z", "indices": {"u": "origin", "i": "individual"}}])
    t.claims.append(claim("zz", "eq:z", "z^{(m)}_{i}", "z^{(p)}_{i}", **{"for": {"i": "individuals"}}))
    assert errors(t, tex_with(display("eq:z", r"z^{(m)}_{i} \;=\; z^{(p)}_{i}"))) == ""


# -- centered symbols and ensemble moments -----------------------------------------------------------------

def cov_claim(level: str | None, rhs: str = "A_{ij}", **kw) -> dict:
    extra = {"replicate_level": level} if level else {}
    return claim("cov", "eq:cov", r"\Cov[g_i, g_j]", rhs, **{"for": {"(i, j)": "all_pairs"}}, **extra, **kw)


COV = display("eq:cov", r"\Cov[g_i, g_j] \;=\; A_{ij}")


def test_an_ensemble_covariance_of_unit_level_arguments_needs_centered_symbols():
    t = translation(cov_claim("traits"))
    msg = errors(t, tex_with(COV))
    assert "ensemble cov (replicate_level traits)" in msg and "needs centered arguments" in msg
    assert "g[i=i], g[i=j]" in msg or "g[i=i]" in msg
    assert errors(centered(translation(cov_claim("traits")), "g"), tex_with(COV)) == ""


def test_the_same_covariance_at_the_population_level_needs_no_centering():
    assert errors(translation(cov_claim(None)), tex_with(COV)) == ""
    assert errors(translation(cov_claim("population")), tex_with(COV)) == ""


def test_a_variance_of_a_population_level_argument_needs_no_centering():
    d = display("eq:vv", r"\Var[V_G] \;=\; V_G")
    t = translation(claim("vv", "eq:vv", r"\Var[V_G]", "V_G", replicate_level="traits"))
    assert errors(t, tex_with(d)) == ""


def test_centered_comes_through_sums_negation_and_scalars():
    d = display("eq:cs", r"\Var[\sum_{k=1}^{M} \beta_k x_{ik}] \;=\; V_E")
    t = translation(claim("cs", "eq:cs", r"\Var[\sum_{k=1}^{M} \beta_k x_{ik}]", "V_E",
                          replicate_level="traits", **{"for": {"i": "individuals"}}))
    assert "needs centered arguments" in errors(t, tex_with(d))
    assert errors(centered(t, "x"), tex_with(d)) == ""


def test_centered_must_be_true_or_false():
    t = translation(cov_claim("traits"))
    t.symbols[next(k for k, e in enumerate(t.symbols) if e["id"] == "g")]["centered"] = "yes"
    assert "`centered` is true or false" in errors(t, tex_with(COV))


def test_centered_is_carried_in_the_plan_symbols():
    d = compile_plan(centered(translation(), "g", "x"), tex_with(), **EVAL)
    by = {s["id"]: s for s in d["symbols"]}
    assert by["g"]["centered"] is True and by["x"]["centered"] is True and "centered" not in by["y"]
    plan = Plan.from_dict(d)
    assert next(s for s in plan.symbols if s.id == "g").centered and not next(
        s for s in plan.symbols if s.id == "y").centered
    assert Plan.from_dict(d).to_dict()["symbols"] == d["symbols"]


# -- the regressor does not depend on what is redrawn ----------------------------------------------------

def cond_claim(level: str, rhs: str, regressor_sym: str = "H") -> dict:
    return claim("cc", "eq:cc", rf"\E[y_i y_j \mid {regressor_sym}_{{ij}}]", rhs,
                 replicate_level=level, **{"for": {"(i, j)": "all_pairs"}})


def cc_tex(rhs: str, regressor_sym: str = "H") -> TexDoc:
    return tex_with(display("eq:cc", rf"\E[y_i y_j \mid {regressor_sym}_{{ij}}] \;=\; {rhs}"))


def test_a_conditional_regressor_that_depends_on_the_redrawn_effects_is_refused():
    msg = errors(translation(cond_claim("traits", "V_G H_{ij}")), cc_tex("V_G H_{ij}"))
    assert "replicate_level traits redraws the effect sizes" in msg and "(H)" in msg
    assert errors(translation(cond_claim("founders", "V_G H_{ij}")), cc_tex("V_G H_{ij}")) == ""


def test_a_conditional_regressor_that_depends_on_the_redrawn_alleles_is_refused():
    msg = errors(translation(cond_claim("founders", "V_G A_{ij}", "A")), cc_tex("V_G A_{ij}", "A"))
    assert "replicate_level founders redraws the founder alleles" in msg and "(A)" in msg
    assert errors(translation(cond_claim("traits", "V_G A_{ij}", "A")), cc_tex("V_G A_{ij}", "A")) == ""


def test_scalars_of_the_scale_may_depend_on_the_redrawn_level():
    # V_G is var(g), which changes with the effect draw, but it is the scale, not the regressor
    assert errors(translation(cond_claim("traits", "V_G Q_{ij}", "Q")), cc_tex("V_G Q_{ij}", "Q")) == ""


def test_an_explicit_regressor_is_checked_too():
    c = cond_claim("traits", "V_G Q_{ij}", "Q")
    c["regressor"] = "H_{ij}"
    assert "(H)" in errors(translation(c), cc_tex("V_G Q_{ij}", "Q"))


def test_the_regressor_side_of_an_ensemble_covariance_is_the_other_side():
    # Cov of centered unit-level arguments = V_G * H_ij: H depends on the effects (level traits)
    d = display("eq:cov", r"\Cov[g_i, g_j] \;=\; V_G H_{ij}")
    t = centered(translation(cov_claim("traits", "V_G H_{ij}")), "g")
    assert "(H)" in errors(t, tex_with(d))
    t = centered(translation(cov_claim("traits", "V_G Q_{ij}")), "g")
    assert errors(t, tex_with(display("eq:cov", r"\Cov[g_i, g_j] \;=\; V_G Q_{ij}"))) == ""


def test_an_unknown_replicate_level_is_refused():
    assert "replicate_level 'seeds'" in errors(translation(cov_claim("seeds")), tex_with(COV))


# -- a traits claim must not read a trait the redraw leaves fixed (design 2.3) --------------------------------

def two_trait_translation(read: str):
    """Scenario ``rm`` with trait y driving mating and trait z riding on the same genomes; a claim
    at level ``traits`` on the variance of ``read`` (``y`` or ``z``)."""
    syms = [{"tex": "V_{Y}", "id": "V_Y", "psgs": "var(y.g)"}, {"tex": "V_{Z}", "id": "V_Z", "psgs": "var(z.g)"}]
    t = translation(claim("ens", "eq:ens", rf"\E[V_{{{read.upper()}}}]", f"V_{{{read.upper()}}}",
                          replicate_level="traits"), symbols=syms)
    t.scenarios["rm"]["replicates"] = {"population": 3, "traits": 5}
    for profile in t.scenarios["rm"]["profiles"].values():
        pop = profile["population"]
        pop["traits"] = {"traits": [
            {"name": "y", "components": [{"kind": "additive", "var": 0.5, "n_causal": 20},
                                         {"kind": "noise", "var": 0.5}]},
            {"name": "z", "components": [{"kind": "additive", "var": 0.5, "n_causal": 20},
                                         {"kind": "noise", "var": 0.5}]}]}
        pop["schedule"] = [{"generations": 1}, {"generations": 3,
                                                "mating": {"assortment": {"on": "y", "r": 0.4}}}]
    return t


def redraw_tex(read: str):
    r = read.upper()
    return tex_with(display("eq:ens", rf"\E[V_{{{r}}}] \;=\; V_{{{r}}}"))


def test_a_traits_claim_reading_a_trait_that_stays_names_it():
    with pytest.raises(CompileError) as e:
        compile_plan(two_trait_translation("y"), redraw_tex("y"), **EVAL)
    msg = str(e.value)
    assert "claim ens" in msg and "replicate_level traits reads y in scenario rm" in msg
    assert "the redraw does not cover" in msg and "replicate_level: population" in msg


def test_a_traits_claim_reading_the_redrawn_trait_of_a_scenario_with_a_driving_trait_compiles():
    d = compile_plan(two_trait_translation("z"), redraw_tex("z"), **EVAL)
    assert d["scenarios"]["rm"]["replicates"] == {"population": 3, "traits": 5}


# -- replicates per level ----------------------------------------------------------------------------------

def level_translation(level, replicates):
    t = centered(translation(cov_claim(level)), "g")
    t.scenarios["rm"]["replicates"] = replicates
    return t


def test_a_claim_with_a_level_needs_a_count_for_that_level_in_each_scenario():
    t = level_translation("traits", 4)
    with pytest.raises(CompileError, match="replicate_level 'traits', but scenario 'rm' has no replicate count"):
        compile_plan(t, tex_with(COV), **EVAL)
    t = level_translation("traits", {"population": 3})
    with pytest.raises(CompileError, match="no replicate count for that level"):
        compile_plan(t, tex_with(COV), **EVAL)
    d = compile_plan(level_translation("traits", {"population": 3, "traits": 5}), tex_with(COV), **EVAL)
    assert d["scenarios"]["rm"]["replicates"] == {"population": 3, "traits": 5}
    assert items(d)["cov"]["options"]["replicate_level"] == "traits"


def test_a_population_claim_needs_no_level_and_an_int_is_the_populations():
    d = compile_plan(level_translation(None, 4), tex_with(COV), **EVAL)
    assert d["scenarios"]["rm"]["replicates"] == 4
    assert Plan.from_dict(d).scenarios["rm"].replicate_counts == {"population": 4}


def test_the_counts_of_a_scenario_are_validated():
    for bad, frag in [({"seeds": 2}, "has the level"), ({"traits": 0}, "positive integer"),
                      ({"traits": 2.5}, "positive integer"), ({"traits": True}, "positive integer"),
                      (0, "positive integer")]:
        with pytest.raises(CompileError, match=frag):
            compile_plan(level_translation(None, bad), tex_with(COV), **EVAL)


def test_replicates_per_profile_compile_and_a_level_must_be_counted_in_every_profile():
    per = {"toy": {"population": 2, "traits": 10, "founders": 2},
           "full": {"population": 6, "traits": 100, "founders": 5}}
    d = compile_plan(level_translation("traits", per), tex_with(COV), **EVAL)
    assert d["scenarios"]["rm"]["replicates"] == per
    t = level_translation("traits", {"toy": {"population": 2, "traits": 10}, "full": {"population": 6}})
    with pytest.raises(CompileError, match="no replicate count for that level"):
        compile_plan(t, tex_with(COV), **EVAL)


def test_replicates_expand_into_studies_that_differ_only_in_the_draw():
    sc = Scenario("s", "simulation", {"toy": {}, "full": {}}, {"population": 2, "traits": 3, "founders": 2})
    assert sc.studies() == [{"replicate": 0, "draws": {}}, {"replicate": 1, "draws": {}}]
    assert sc.studies(["traits"]) == [
        {"replicate": r, "draws": d} for r in (0, 1) for d in ({}, {"traits": 1}, {"traits": 2})]
    both = sc.studies(["traits", "founders", "population"])
    assert len(both) == 2 * (1 + 2 + 1)                       # draw 0 of every level is one study
    assert {"replicate": 1, "draws": {"founders": 1}} in both
    with pytest.raises(ValueError, match="no replicate count for level 'founders'"):
        Scenario("s", "simulation", {"toy": {}, "full": {}}, {"traits": 3}).studies(["founders"])
    assert Scenario("s", "simulation", {"toy": {}, "full": {}}, 3).population_replicates == 3
    assert Scenario("s", "simulation", {"toy": {}, "full": {}}, {"traits": 3}).population_replicates == 1


# -- where a leaf is measured (on, on_symbol) -------------------------------------------------------------

def on_claim(**kw) -> dict:
    return claim("vy", "eq:vy", r"V_Y^{(t)}", r"V_A^{(t)} + V_E", **{"for": {"t": "generations"}}, **kw)


def test_on_and_on_symbol_are_accepted_and_carried():
    t = translation(on_claim(on={"generation": "t+1"}, on_symbol={"V_A": {"generation": "t"}}))
    d = compile_plan(t, TexDoc.from_text(TEX_TEXT), **EVAL)
    o = items(d)["vy"]["options"]
    assert o["on"] == {"generation": "t+1"} and o["on_symbol"] == {"V_A": {"generation": "t"}}


@pytest.mark.parametrize("kw, fragment", [
    ({"on": {"generation": "s+1"}}, "the generation letter 's' is not bound by `for`"),
    ({"on": {"generation": "each"}}, "a generation is an integer, or a generation letter"),
    ({"on": {"cohort": "sample"}}, "unknown key(s) ['cohort'] of `on`"),
    ({"on": "t"}, "`on` is a mapping"),
    ({"on_symbol": {"nope": {"generation": "t"}}}, "on_symbol names 'nope'"),
    ({"on_symbol": {"V_A": "t"}}, "on_symbol V_A: a mapping"),
    ({"on_symbol": {"V_A": {"generation": "u"}}}, "the generation letter 'u'"),
])
def test_on_is_validated(kw, fragment):
    assert fragment in errors(translation(on_claim(**kw)), TexDoc.from_text(TEX_TEXT))


def test_a_symbols_own_on_is_validated():
    t = translation(on_claim())
    for e in t.symbols:
        if e["id"] == "V_A":
            e["on"] = {"generation": "eq+1"}          # `eq` alone is the equilibrium window (design 4.5)
    assert "a generation is an integer, or a generation letter" in errors(t, TexDoc.from_text(TEX_TEXT))
    for e in t.symbols:
        if e["id"] == "V_A":
            e["on"] = {"generation": "t-1"}
    assert errors(t, TexDoc.from_text(TEX_TEXT)) == ""


def test_generations_parse_as_expressions_in_the_claims_letter():
    assert parse_generation("t") == ("t", 0) and parse_generation("t+1") == ("t", 1)
    assert parse_generation("t - 1") == ("t", -1) and parse_generation(3) == (None, 3)
    assert parse_generation("0") == (None, 0)
    for bad in ("each", 1.5, True, -1, "t+x"):
        with pytest.raises(ValueError):
            parse_generation(bad)


def test_precedence_is_on_symbol_then_the_symbols_on_then_the_claims_on():
    options = {"on": {"generation": "t+1"}, "on_symbol": {"V_A": {"generation": 0}}}
    assert resolve_on(options, "V_A", {"generation": "t"}) == {"generation": 0}
    assert resolve_on(options, "V_Y", {"generation": "t"}) == {"generation": "t"}
    assert resolve_on(options, "rho_y", {}) == {"generation": "t+1"}
    assert resolve_on(options, None, None) == {"generation": "t+1"}
    assert resolve_on({}, "V_A", None) == {}


def test_the_plan_resolves_on_for_a_claim():
    t = translation(on_claim(on={"generation": "t+1"}, on_symbol={"V_E": {"generation": 0}}))
    plan = Plan.from_dict(compile_plan(t, TexDoc.from_text(TEX_TEXT), **EVAL))
    c = next(c for c in plan.claims if c.id == "vy")
    assert plan.on_for(c, "V_A") == {"generation": "t"}          # the symbol's own on
    assert plan.on_for(c, "V_E") == {"generation": 0}            # on_symbol first
    assert plan.on_for(c, "V_Y") == {"generation": "t+1"}        # the claim's on


# -- entry status skip --------------------------------------------------------------------------------------

def test_a_skipped_entry_with_a_reason_is_kept_without_sides_and_is_not_parsed():
    t = translation(claim("linear", "eq:g", r"\E[\beta_k \beta_l]", "not parsed {{", status="skip",
                          reason="only the linearity of expectation; the lines around it carry the content"))
    d = compile_plan(t, TexDoc.from_text(TEX_TEXT), **EVAL)
    it = items(d)["linear"]
    assert it["status"] == "skip" and "linearity of expectation" in it["reason"]
    assert it["lhs"] is None and it["rhs"] is None


# -- a traits claim needs a scenario whose traits can be redrawn (design 2.3) ---------------------------------

def test_a_traits_claim_on_a_scenario_whose_trait_drives_mating_is_refused_at_compile():
    t = level_translation("traits", {"population": 3, "traits": 5})
    for profile in t.scenarios["rm"]["profiles"].values():
        profile["population"]["schedule"] = [{"generations": 1}, {
            "generations": 3, "mating": {"assortment": {"on": "y", "r": 0.4}}}]
    with pytest.raises(CompileError) as e:
        compile_plan(t, tex_with(COV), **EVAL)
    msg = str(e.value)
    assert "claim cov" in msg and "replicate_level traits cannot be used on scenario rm" in msg
    assert "y (it drives mating)" in msg and "replicate_level: population" in msg
    # the same claim at the population level is not affected
    t = level_translation(None, 4)
    for profile in t.scenarios["rm"]["profiles"].values():
        profile["population"]["schedule"] = [{"generations": 4, "mating": {"assortment": {"on": "y", "r": 0.4}}}]
    compile_plan(t, tex_with(COV), **EVAL)


# -- the equilibrium window (design 4.5) -------------------------------------------------------------------

EQ_SYMBOL = {"tex": r"V_A^{(eq)}", "id": "V_Aeq", "psgs": "var(g)", "on": {"generation": "eq"}}
EQ_TEX = display("eq:vaeq", r"V_A^{(eq)} \;=\; V_G")


def eq_translation(scenarios=None, **kw) -> Translation:
    return translation(claim("vaeq", "eq:vaeq", r"V_A^{(eq)}", "V_G", **kw), symbols=[EQ_SYMBOL],
                       scenarios=scenarios)


def compile_errors(t: Translation, doc: TexDoc) -> str:
    try:
        compile_plan(t, doc, **EVAL)
    except CompileError as e:
        return str(e)
    return ""


def test_a_symbol_at_equilibrium_needs_a_scenario_with_an_equilibrium_window():
    doc = tex_with(EQ_TEX)
    assert "reads a quantity at equilibrium" in compile_errors(eq_translation(), doc)
    d = compile_plan(eq_translation({"rm": {"equilibrium": {"from": 2}}}), doc, **EVAL)
    assert d["scenarios"]["rm"]["equilibrium"] == {"from": 2}
    assert d["scenarios"]["am_from_rm"].get("equilibrium") is None
    assert next(s for s in d["symbols"] if s["id"] == "V_Aeq")["on"] == {"generation": "eq"}
    assert Plan.from_dict(d).to_dict()["scenarios"] == d["scenarios"]


def test_a_claims_own_on_at_equilibrium_needs_the_window_too():
    t = translation(claim("vaeq", "eq:vaeq", r"V_G", "V_G", on={"generation": "eq"}))
    assert "reads a quantity at equilibrium" in compile_errors(t, tex_with(display("eq:vaeq", r"V_G \;=\; V_G")))


def test_the_equilibrium_field_is_validated_in_the_compiler():
    doc = tex_with(EQ_TEX)
    for bad, fragment in (({"from": 1.5}, "equilibrium.from is an integer"), ({"to": 3}, "equilibrium is {from: t}"),
                          ({"from": 4}, "the window holds 1 generation"), ({"from": 9}, "the window holds 0")):
        with pytest.raises(CompileError, match=fragment.replace("{", r"\{").replace("}", r"\}")):
            compile_plan(eq_translation({"rm": {"equilibrium": bad}}), doc, **EVAL)
    # the origin moves the end of the window: rm has generations t = 0..4 at origin 0
    ok = eq_translation({"rm": {"equilibrium": {"from": 3}, "generation_origin": {"generation": 1}}})
    with pytest.raises(CompileError, match="holds 1 generation"):
        compile_plan(ok, doc, **EVAL)


def test_a_per_profile_window_is_checked_against_each_profile():
    doc = tex_with(EQ_TEX)
    ok = eq_translation({"rm": {"equilibrium": {"from": {"toy": 2, "full": 2}}}})
    assert compile_plan(ok, doc, **EVAL)["scenarios"]["rm"]["equilibrium"] == {"from": {"toy": 2, "full": 2}}
    with pytest.raises(CompileError, match="window holds 1 generation"):
        compile_plan(eq_translation({"rm": {"equilibrium": {"from": {"toy": 2, "full": 4}}}}), doc, **EVAL)
