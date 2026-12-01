"""Lowering: where a leaf is measured (`on_symbol`, then the symbol's `on`, then the claim's, design
5.8), a shifted selector in a plain expression, and a claim whose sides differ in their site index."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import expr as ex

from test_judging_triage import SYMBOLS, S, claim, plan


def lowered(c, symbols=None):
    p = plan([c])
    if symbols is not None:
        p["symbols"] = symbols
    eng = E.Engine(p, "toy")
    chk = next(ch for ch, _ in eng.claim_runs if ch.subject["id"] == c["label"])
    return chk


def leaves(chk):
    return [m for lf in chk.leaves.values() for m in E._measured(lf)]


def with_on(**on_by_id):
    syms = copy.deepcopy(SYMBOLS)
    for s in syms:
        if s["id"] in on_by_id:
            s["on"] = on_by_id[s["id"]]
    return syms


def va_claim(**options):
    return claim("va", 1, S("V_A"), ex.Num(0.5), for_={"t": "generations"}, options=options)


def site_claim(**options):
    """beta_k against p_k/2 over sites and generations: a lowered claim (its symbols are indexed)."""
    return claim("bp", 1, S("beta", k="k"), ex.mul(ex.Num(0.5), S("p", k="k")),
                 for_={"t": "generations", "k": "sites"}, options=options)


def shifts(chk):
    by = {}
    for m in leaves(chk):
        by[m.shown.split(" @")[0]] = (m.shift, dict(m.dims), m.on["generation"])
    return by


# -- on_symbol -------------------------------------------------------------------------------------

def test_on_symbol_moves_a_leaf_off_the_claims_generation():
    """Before, the lowering read only the claim's `on`: beta_k was measured at t+1 whatever
    `on_symbol` said."""
    by = shifts(lowered(site_claim(on={"generation": "t+1"})))
    assert by["each(beta; over=sites)"][0] == {"t": 1}
    by = shifts(lowered(site_claim(on={"generation": "t+1"}, on_symbol={"beta": {"generation": "t"}})))
    assert by["each(beta; over=sites)"][0] == {}
    assert by["each(0.5 * p; over=sites)"][0] == {"t": 1}          # p has none: the claim's


def test_on_symbol_takes_a_literal_generation():
    by = shifts(lowered(site_claim(on={"generation": "t+1"}, on_symbol={"beta": {"generation": 0}})))
    assert by["each(beta; over=sites)"][1].get("generation") is None
    assert by["each(beta; over=sites)"][2] == 0


def test_precedence_on_symbol_then_the_symbols_on_then_the_claims():
    c = site_claim(on={"generation": 2})
    assert shifts(lowered(c))["each(beta; over=sites)"][2] == 2
    syms = with_on(beta={"generation": 1})
    assert shifts(lowered(c, syms))["each(beta; over=sites)"][2] == 1        # the symbol's `on`
    c = site_claim(on={"generation": 2}, on_symbol={"beta": {"generation": 0}})
    assert shifts(lowered(c, syms))["each(beta; over=sites)"][2] == 0        # `on_symbol` beats both


def test_symbols_in_one_request_that_name_different_places_are_an_error():
    c = claim("mix", 1, ex.mul(S("beta", k="k"), S("p", k="k")), S("q", k="k"),
              for_={"t": "generations", "k": "sites"},
              options={"on_symbol": {"beta": {"generation": "t"}, "p": {"generation": "t+1"}}})
    chk = lowered(c)
    assert chk.problem and "different places" in str(chk.problem)


# -- a shifted selector in a plain expression -----------------------------------------------------

def gamma(**idx):
    return S("gamma", **idx)


def test_a_shifted_selector_without_a_site_letter_is_lowered():
    """`gamma[t=t+1]` has no site index and `for` no site letter: the text route, measured per site
    with the record's `site`, the generation shifted by one. Before it was refused as a site-level
    expression over no site letter."""
    c = claim("sh", 1, gamma(t="t+1"), ex.mul(ex.Num(0.5), gamma(t="t")), for_={"t": "generations"},
              options={"aggregate": "regression"})
    chk = lowered(c)
    assert chk.problem is None and chk.form == "population"
    lhs, rhs = leaves(chk)
    assert lhs.shift == {"t": 1} and rhs.shift == {}
    assert lhs.dims == {"generation": "t"}


def test_a_numeric_selector_is_lowered_too():
    c = claim("num", 1, gamma(t="0"), ex.mul(ex.Num(0.5), gamma(t="t")), for_={"t": "generations"},
              options={"aggregate": "regression"})
    chk = lowered(c)
    assert chk.problem is None
    assert [m.on["generation"] for m in leaves(chk)][0] == 0


def test_a_selector_with_a_site_letter_keeps_it():
    c = claim("shk", 1, gamma(t="t+1", k="k"), ex.mul(ex.Num(0.5), gamma(t="t", k="k")),
              for_={"t": "generations", "k": "sites"}, options={"aggregate": "regression"})
    lhs, rhs = leaves(lowered(c))
    assert lhs.dims == {"generation": "t", "site": "k"} and lhs.shift == {"t": 1}


# -- sides with different site indices -------------------------------------------------------------

def test_a_per_site_side_against_a_replicate_scalar_is_an_unlowerable_claim():
    """gamma_k (one value per site) against V_A (one value per replicate): every site would be
    compared with the one value."""
    c = claim("mm", 1, gamma(k="k"), S("V_A"), for_={"k": "sites"}, options={"aggregate": "regression"})
    chk = lowered(c)
    assert chk.problem and "per site" in str(chk.problem)


def test_a_per_site_side_against_a_plain_expression_with_a_site_sum_is_fine():
    """A scalar sum(...; over=sites) leaf inside a side is not a mismatch; neither is a number."""
    c = claim("ok", 1, ex.mul(S("V_A"), gamma(k="k")), ex.mul(ex.Num(0.5), gamma(k="k")),
              for_={"k": "sites"}, options={"aggregate": "regression"})
    assert lowered(c).problem is None
    c = claim("num2", 1, gamma(k="k"), ex.Num(0.25), for_={"k": "sites"})
    assert lowered(c).problem is None
    c = claim("sum", 1, S("V_A"), ex.Sum("k", ex.mul(S("beta", k="k"), S("beta", k="k")), None, None,
                                          None, "site"),
              for_={"k": "sites"})
    assert lowered(c).problem is None
