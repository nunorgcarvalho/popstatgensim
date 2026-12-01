"""Attenuation risk of a regression claim with noise on both sides (integration design 4.3).

The judge fits the reverse regression when both sides are realized statistics with independent
sampling noise, reports the product of the two slopes, and flags `attenuation_risk` (and calls a
violated slope inconclusive) when both slopes and their product are below 1. The engine decides
"noise on both sides" on the canonical requests after lowering: a side of exact quantities
(`each` over site parameters, spec values, numbers) is exact, and two sides made of the same
requests share their noise."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from popstatgensim.checks.core import expr as ex
from popstatgensim.checks.core import judge as J
from popstatgensim.checks.core.records import CheckResult

sys.path.insert(0, str(Path(__file__).parent))
from test_judging_triage import N_SITES, S, claim, plan, per_site, result, run

RHO = 1.0          # noise variance over signal variance, on each side


def noisy_pair(rng, n_rep=8, n=300, rho=RHO):
    """Two independent noisy estimates of one per-site quantity, per replicate."""
    q = rng.normal(0, 1, n)
    sd = np.sqrt(rho)
    return (q + rng.normal(0, sd, (n_rep, n)), q + rng.normal(0, sd, (n_rep, n)))


# -- the judge ----------------------------------------------------------------------------------

def test_two_noisy_sides_are_inconclusive_with_attenuation_risk_not_violated():
    lhs, rhs = noisy_pair(np.random.default_rng(1))
    labels = list(range(lhs.shape[1]))
    plain = J.judge_indexed(lhs, rhs, labels, relation="=", tolerance={"rel": 0.05}, z=3.0,
                            aggregate="regression")
    assert plain["verdict"] == "violated" and "attenuation_risk" not in plain["flags"]
    assert "reverse_slope" not in plain
    out = J.judge_indexed(lhs, rhs, labels, relation="=", tolerance={"rel": 0.05}, z=3.0,
                          aggregate="regression", noisy_sides=True)
    assert out["verdict"] == "inconclusive"
    assert "attenuation_risk" in out["flags"]
    # equal noise on both sides: each slope is 1 / (1 + rho), and their product is its square
    assert out["lhs"] == pytest.approx(1 / (1 + RHO), abs=0.05)
    assert out["reverse_slope"] == pytest.approx(1 / (1 + RHO), abs=0.05)
    assert out["slope_product"] == pytest.approx(out["lhs"] * out["reverse_slope"], abs=0.01)
    assert out["slope_product"] < 1 and any("attenuation" in m for m in out["messages"])


def test_a_slope_above_one_with_noisy_sides_keeps_the_ordinary_verdict():
    """A real overshoot: the forward slope is above 1, so it is not attenuation."""
    rng = np.random.default_rng(2)
    q = rng.normal(0, 1, 400)
    rhs = np.broadcast_to(q, (8, 400)) + rng.normal(0, 0.1, (8, 400))
    lhs = 1.5 * rhs + rng.normal(0, 0.1, (8, 400))
    out = J.judge_indexed(lhs, rhs, list(range(400)), relation="=", tolerance={"rel": 0.05},
                          z=3.0, aggregate="regression", noisy_sides=True)
    assert out["verdict"] == "violated" and "attenuation_risk" not in out["flags"]
    assert out["reverse_slope"] < 1 and out["slope_product"] < 1.01


def test_noisy_sides_that_agree_hold_and_report_the_reverse_slope():
    rng = np.random.default_rng(3)
    q = rng.normal(0, 1, 400)
    lhs = np.broadcast_to(q, (8, 400)) + rng.normal(0, 0.01, (8, 400))
    rhs = np.broadcast_to(q, (8, 400)) + rng.normal(0, 0.01, (8, 400))
    out = J.judge_indexed(lhs, rhs, list(range(400)), relation="=", tolerance={"rel": 0.05},
                          z=3.0, aggregate="regression", noisy_sides=True)
    assert out["verdict"] == "holds" and "attenuation_risk" not in out["flags"]
    assert out["slope_product"] == pytest.approx(1.0, abs=0.01)


def test_reverse_slope_is_the_product_partner_of_the_squared_correlation():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 200)
    y = 0.7 * x + rng.normal(0, 1, 200)
    b, *_ = J.regression_coefficients(y, x)
    assert b * J.reverse_slope(y, x) == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
    assert J.reverse_slope(np.ones(5), x[:5]) is None


# -- the engine ---------------------------------------------------------------------------------

BETA = np.linspace(0.1, 0.8, N_SITES)


def world(noise_sd, gamma_scale=1.0):
    """gamma and p_now are noisy per-site estimates of beta (each with its own noise); beta is a
    parameter (exact)."""
    def fn(text, on, spec, rng):
        if text == "each(gamma; over=sites)":
            return per_site(gamma_scale * BETA + rng.normal(0, noise_sd, N_SITES))
        if text == "each(p_now; over=sites)":
            return per_site(BETA + rng.normal(0, noise_sd, N_SITES))
        if text == "each(beta; over=sites)":
            return per_site(BETA, se=0.0)
        raise AssertionError(text)
    return fn


SYMS = {"id": "p_now", "tex": "\\hat p_k", "indices": {"k": "site"}, "bindings": {"psgs": "p_now"}}


def regression_claim(rhs, label="r"):
    return claim(label, 1, S("gamma", k="k"), rhs, for_={"k": "sites"},
                 options={"aggregate": "regression"})


def run_with_p_now(c, fn, replicates=30):
    p = plan([c], replicates=replicates)
    p["symbols"].append(dict(SYMS))
    return run(p, fn)


def test_engine_flags_two_noisy_sides_and_reports_the_reverse_slope():
    _, res, _ = run_with_p_now(regression_claim(S("p_now", k="k")), world(0.15))
    rec = result(res, "r")
    assert isinstance(rec, CheckResult)
    assert rec.verdict.value == "inconclusive" and "attenuation_risk" in rec.flags
    assert rec.reverse_slope is not None and rec.slope_product is not None
    assert rec.reverse_slope < 1 and rec.slope_product < 1
    assert any("attenuation" in m for m in rec.messages)
    assert CheckResult.from_dict(rec.to_dict()).slope_product == rec.slope_product


def test_engine_without_the_rule_the_same_data_would_be_violated(monkeypatch):
    from popstatgensim.checks import engine as E
    monkeypatch.setattr(E.Engine, "_noisy_sides", lambda self, chk: False)
    _, res, _ = run_with_p_now(regression_claim(S("p_now", k="k")), world(0.15))
    rec = result(res, "r")
    assert rec.verdict.value == "violated" and rec.reverse_slope is None


def test_engine_an_exact_side_keeps_the_ordinary_verdict():
    """beta is a site parameter, so `each(beta)` is exact: a wrong slope is violated."""
    _, res, _ = run_with_p_now(regression_claim(S("beta")), world(1e-3, gamma_scale=1.3))
    rec = result(res, "r")
    assert rec.verdict.value == "violated"
    assert "attenuation_risk" not in rec.flags and rec.reverse_slope is None


def test_engine_the_same_request_on_both_sides_shares_its_noise():
    c = regression_claim(S("gamma", k="k"))
    _, res, _ = run_with_p_now(c, world(0.15))
    rec = result(res, "r")
    assert rec.reverse_slope is None and "attenuation_risk" not in rec.flags


def test_the_report_shows_the_reverse_slope_and_product():
    from popstatgensim.checks.report import page
    rec = CheckResult({"type": "claim", "id": "r"}, "derived", "simulation", "inconclusive",
                      relation="=", flags=["attenuation_risk"], reverse_slope=0.48,
                      slope_product=0.23).to_dict()
    html = page.panel(rec)
    assert "attenuation risk" in html and "reverse slope" in html and "slope product" in html
