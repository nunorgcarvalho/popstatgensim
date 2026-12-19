"""The pooled no-trend check (design 4.5): a claim that pools a per-site quantity at equilibrium (a
regression or a mean over sites) gets one no-trend check for the quantity, the projection of each
site's drift on its window mean, instead of one test per site. Under drift each site's value is a
random walk, which a per-site test (its error from the residuals of a few generations) reads as a
trend at a few sites out of thousands; a real approach to equilibrium moves every site by the same
fraction of itself, which the projection measures."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import judge as J

sys.path.insert(0, str(Path(__file__).parent))
from test_judging_triage import Fake, S, claim, result  # noqa: E402

N_SITES = 400
GENS = list(range(10))                       # the founders and 9 generations after them
BETA = np.linspace(-1.0, 1.0, N_SITES)
BETA = BETA[np.abs(BETA) > 0.05]             # effects of both signs, none near 0
N_SITES = BETA.size

SYMBOLS = [
    {"id": "gamma_eq", "tex": r"g^{(\mathrm{eq})}_k", "indices": {"k": "site"},
     "bindings": {"psgs": "gamma"}, "on": {"generation": "eq"}},
    {"id": "beta", "tex": "b_k", "indices": {"k": "site"}, "bindings": {"psgs": "beta"}},
    {"id": "r_eq", "tex": r"r^{(\mathrm{eq})}", "bindings": {"psgs": "corr(y[i], y[j]; pairs=mates)"},
     "on": {"generation": "eq"}},
]


def eq_scenario(replicates=1, start=2):
    pop = {"genome": {"kind": "unlinked_sites", "n_sites": N_SITES},
           "founders": {"kind": "independent", "n": 100},
           "traits": {"traits": [{"name": "y", "components": [
               {"kind": "additive", "var": 0.5}, {"kind": "noise", "var": 0.5}]}]},
           "seed": {"project": 1}, "schedule": [{"generations": len(GENS) - 1}]}
    return {"kind": "simulation", "scales": {"toy": {"population": pop}}, "replicates": replicates,
            "equilibrium": {"from": start}}


def window_world(walk_sd=0.004, ar_sd=0.004, trend=0.0, se=1e-4):
    """gamma_k(t) = beta_k (1 + trend * (t - t_first) / span), plus per site a random walk (the
    drift of allele frequencies) and noise that halves each generation (the sampling LD of unlinked
    sites), measured with a small within-run standard error; beta fixed per site."""
    def fn(text, on, spec, rng):
        if text == "each(beta; over=sites)":
            return {"value": list(BETA), "se": [0.0] * N_SITES, "se_method": "analytic",
                    "index": {"name": "site", "labels": list(range(N_SITES))}}
        if text == "each(gamma; over=sites)":
            gens = on["generation"]
            assert isinstance(gens, list), on
            t = np.asarray(gens, dtype=float)
            walk = np.cumsum(rng.normal(0, walk_sd, (t.size, N_SITES)), axis=0)
            ar = np.zeros((t.size, N_SITES))
            ar[0] = rng.normal(0, ar_sd, N_SITES)
            for g in range(1, t.size):
                ar[g] = 0.5 * ar[g - 1] + rng.normal(0, ar_sd * np.sqrt(0.75), N_SITES)
            frac = (t - t[0]) / (t[-1] - t[0])
            vals = BETA[None, :] * (1 + trend * frac[:, None]) + walk + ar
            labels = [[int(g), k] for g in gens for k in range(N_SITES)]
            return {"value": list(vals.ravel()), "se": [se] * vals.size, "se_method": "analytic",
                    "index": {"name": ["generation", "site"], "labels": labels}}
        if text == "corr(y[i], y[j]; pairs=mates)":
            gens = on["generation"]
            vals = 1.0 + 0.001 * rng.normal(size=len(gens))
            return {"value": list(vals), "se": [0.001] * len(gens), "se_method": "analytic",
                    "index": {"name": "generation", "labels": list(gens)}}
        raise AssertionError(text)
    return fn


def gamma_claim(aggregate):
    return claim("geq", 1, S("gamma_eq", k="k"), S("beta"), relation="≈", for_={"k": "sites"},
                 options={"aggregate": aggregate}, tolerance={"rel": 0.05})


def plan(items, scenarios):
    return {"schema": "psgs.plan/1", "document": {}, "conventions": {}, "tolerance": {},
            "relation_sets": {}, "symbols": copy.deepcopy(SYMBOLS), "scenarios": scenarios,
            "items": items}


def run(aggregate, world, replicates=1):
    p = plan([gamma_claim(aggregate)], {"sc": eq_scenario(replicates)})
    return E.Engine(p).run(Fake(world))


def trend(res):
    (t,) = [r for r in res if "equilibrium_trend" in r.flags]
    return t


def test_a_per_site_test_reads_drift_as_a_trend():
    # the old per-site judgement, kept for a claim judged site by site (aggregate: each): the random
    # walk of single sites trips it although nothing moves the population as a whole
    t = trend(run("each", window_world()))
    assert t.verdict.value == "violated"
    bad = [r for r in t.table if r["verdict"] == "violated"]
    assert 0 < len(bad) < N_SITES // 5


def test_a_pooled_claim_gets_a_pooled_no_trend_check_that_drift_does_not_trip():
    res = run("regression", window_world())
    t = trend(res)
    assert t.verdict.value == "holds", (t.lhs, t.se, t.band, t.messages)
    assert "pooled over" in " ".join(t.messages)
    assert t.tolerance == {"rel": 0.01, "of": "eq_scale"} and t.band == pytest.approx(0.01)
    assert abs(t.lhs) < 0.005 and t.se is not None and t.se > 0
    assert len(t.table) == N_SITES                     # the per-site drifts stay in the table
    assert result(res, "geq").verdict.value != "error"


def test_the_pooled_check_still_catches_a_real_trend():
    # every site moves by 5% of its equilibrium value over the window (an approach to equilibrium),
    # whatever the sign of its value: the projection is 0.05, against a band of 0.01
    t = trend(run("regression", window_world(trend=0.05)))
    assert t.verdict.value == "violated"
    assert t.lhs == pytest.approx(0.05, abs=0.005)
    # and with replicates the spread of the projection across them gives the error
    t6 = trend(run("regression", window_world(trend=0.05), replicates=6))
    assert t6.verdict.value == "violated" and t6.replicates == 6
    assert trend(run("regression", window_world(), replicates=6)).verdict.value == "holds"


def test_a_trend_below_the_band_or_lost_in_the_noise_is_not_a_violation():
    assert trend(run("regression", window_world(trend=0.002))).verdict.value == "holds"
    # noise so wide that one run cannot tell: inconclusive, not a pass
    t = trend(run("regression", window_world(ar_sd=0.5, trend=0.0)))
    assert t.verdict.value == "inconclusive" and t.replicates_needed


def test_mean_reverting_noise_does_not_bias_the_projection():
    # the scale is the window mean, not the first generation: sampling LD that halves each
    # generation would make a site that started high fall (a negative drift tied to its first value)
    # within its own error (about 0.01 here, as large as the band): a fixed 0.01 held for one
    # seed only, and the seeds follow the plan's digest
    t = trend(run("regression", window_world(walk_sd=0.0, ar_sd=0.3), replicates=6))
    assert abs(t.lhs) < 3 * t.se and t.verdict.value != "violated"


def test_projection_coefficient_and_its_error():
    s = np.array([1.0, -2.0, 3.0, -4.0])
    c, se = J.projection_coefficient(0.1 * s, s)
    assert c == pytest.approx(0.1) and se == pytest.approx(0.0, abs=1e-12)
    v = 0.1 * s + np.array([0.01, -0.02, 0.0, 0.03])
    c, se = J.projection_coefficient(v, s)
    resid = v - c * s
    assert se == pytest.approx(np.sqrt((resid ** 2).sum() / 3 / (s ** 2).sum()))
    # a stated per-label error larger than the scatter wins
    _, se2 = J.projection_coefficient(v, s, within_se=np.full(4, 1.0))
    assert se2 == pytest.approx(np.sqrt((s ** 2).sum()) / (s ** 2).sum())
    with pytest.raises(J.JudgeError):
        J.projection_coefficient(np.ones(3), np.zeros(3))


def test_judge_indexed_projection_bands_and_replicates():
    s = np.tile(np.array([1.0, -2.0, 3.0, -4.0, 5.0]), (4, 1))
    rng = np.random.default_rng(0)
    L = 0.03 * s + rng.normal(0, 1e-3, s.shape)
    out = J.judge_indexed(L, np.zeros_like(L), list(range(5)), relation="=",
                          tolerance={"rel": 0.01}, z=3.0, aggregate="projection", scale=s)
    assert out["verdict"] == "violated" and out["lhs"] == pytest.approx(0.03, abs=2e-3)
    # an absolute floor is read in units of the scale's root mean square
    out = J.judge_indexed(L, np.zeros_like(L), list(range(5)), relation="=",
                          tolerance={"abs": 0.5}, z=3.0, aggregate="projection", scale=s)
    assert out["band"] == pytest.approx(0.5 / np.sqrt((s[0] ** 2).mean()))
    with pytest.raises(J.JudgeError, match="scale"):
        J.judge_indexed(L, np.zeros_like(L), list(range(5)), relation="=", tolerance={"rel": 0.01},
                        z=3.0, aggregate="projection")


def test_a_scalar_quantity_of_a_pooled_claim_keeps_the_drift_against_its_window_mean():
    c = claim("geq2", 1, S("gamma_eq", k="k"), E.ex.Op("mul", (S("beta"), S("r_eq"))), relation="≈",
              for_={"k": "sites"}, options={"aggregate": "regression"}, tolerance={"rel": 0.05})
    res = E.Engine(plan([c], {"sc": eq_scenario(1)})).run(Fake(window_world()))
    ts = [r for r in res if "equilibrium_trend" in r.flags]
    (scalar,) = [r for r in ts if r.provenance["check"] == "claim geq2.equilibrium[r_eq]"]
    (site,) = [r for r in ts if r is not scalar]
    assert "pooled over" not in " ".join(scalar.messages)
    assert scalar.band == pytest.approx(0.01, rel=0.01)         # 1% of a window mean of about 1
    assert "pooled over" in " ".join(site.messages) and "each(gamma; over=sites)" in site.messages[0]
