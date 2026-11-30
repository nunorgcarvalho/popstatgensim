"""GREML through Falconer: recovery, names, the eigen session, indefinite components."""

import json

import numpy as np
import pytest

pytest.importorskip("falconer")

from helpers import estimator_sims as S  # noqa: E402

from popstatgensim.cohort import GRM  # noqa: E402
from popstatgensim.estimators import GREML_DEFAULTS, GremlSession, greml  # noqa: E402

Z = 5.0   # |estimate - truth| < Z se: fails less than once in 10^6 runs


@pytest.fixture(scope="module")
def one():
    rng = np.random.default_rng(11)
    n, m = 800, 1600
    G, p = S.genotypes(rng, n, m)
    X = S.standardize(G, p)
    y = S.phenotype(rng, [X], [0.6], 0.4)
    return S.grm(X), y


@pytest.fixture(scope="module")
def two():
    rng = np.random.default_rng(12)
    n, m = 800, 2400
    G, p = S.genotypes(rng, n, m)
    X = S.standardize(G, p)
    Xa, Xb = X[:, : m // 2], X[:, m // 2:]
    y = S.phenotype(rng, [Xa, Xb], [0.5, 0.1], 0.4)
    return S.grm(Xa, "a"), S.grm(Xb, "b"), y


def _rdr(rng, n, m):
    """Offspring, parental and cross GRMs of trios with independent parents."""
    p = rng.uniform(0.1, 0.5, m)
    Gm, Gf = rng.binomial(2, p, (n, m)), rng.binomial(2, p, (n, m))
    Go = rng.binomial(1, Gm / 2) + rng.binomial(1, Gf / 2)
    sd = np.sqrt(2 * p * (1 - p))
    Xo = (Go - 2 * p) / sd
    Xp = (Gm + Gf - 4 * p) / sd
    Roo = GRM(Xo @ Xo.T / m, m, label="o")
    Rpp = GRM(Xp @ Xp.T / (2 * m), m, label="p")
    Rop = GRM((Xo @ Xp.T + Xp @ Xo.T) / (2 * m), m, label="op")
    y = Xo @ rng.normal(0, np.sqrt(0.4 / m), m) + Xp @ rng.normal(0, np.sqrt(0.1 / m), m) \
        + rng.normal(0, np.sqrt(0.5), n)
    return Roo, Rpp, Rop, y


def _within(r, name, truth):
    est, se = r.params[name]
    assert abs(est - truth) < Z * se, (name, est, se, truth)


def test_one_component_recovers_truth_and_names(one):
    K, y = one
    truth = {"var_snp": 0.6, "var_e": 0.4, "h2_snp": 0.6}
    r = greml(y, K, truth=truth)
    assert r.method == "greml"
    assert set(r.params) == {"var_snp", "var_e", "h2_snp", "h2", "beta_intercept"}
    for name, t in truth.items():
        _within(r, name, t)
    rows = r.compare()
    assert [row[0] for row in rows] == list(truth)
    for name, est, se, t, z in rows:
        assert z == pytest.approx((est - t) / se)
    assert r.diagnostics["solver"] == "direct" and r.diagnostics["double"] is True
    assert r.diagnostics["converged"] and r.diagnostics["n_used"] == len(y)
    assert r.versions["falconer"] and r.messages and "total" in r.timing
    json.dumps(r.to_dict())


def test_two_components_follow_labels(one, two):
    Ka, Kb, y = two
    r = greml(y, [Ka, Kb])
    assert {"var_a", "var_b", "var_e", "h2_a", "h2_b", "h2", "enrich_a", "enrich_b"} <= set(r.params)
    _within(r, "var_a", 0.5)
    _within(r, "var_b", 0.1)
    _within(r, "var_e", 0.4)
    _within(r, "h2", 0.6)
    assert r.diagnostics["components"] == ["a", "b"]
    # names= overrides labels; bare arrays get grm1, grm2
    r2 = greml(y, [Ka.K, Kb.K], names=["chr1", "chr2"])
    assert r2.params["var_chr1"][0] == pytest.approx(r.params["var_a"][0], rel=1e-6)
    assert "var_grm1" in greml(one[1], one[0].K).params


def test_falconer_options_reach_the_solver(one):
    K, y = one
    assert GREML_DEFAULTS == {"solver": "direct", "double": True}
    r = greml(y, K, solver="chol", n_probes=30, seed=2)
    assert r.diagnostics["solver"] == "chol" and r.diagnostics["double"] is False
    assert "mc_rel" in r.diagnostics
    r32 = greml(y, K, double=False)
    assert r32.diagnostics["double"] is False
    assert r32.params["var_snp"][0] == pytest.approx(greml(y, K).params["var_snp"][0], abs=1e-3)


def test_covariates_and_missing_values(one):
    K, y = one
    rng = np.random.default_rng(5)
    C = rng.standard_normal((len(y), 2))
    yc = y + C @ np.array([2.0, -1.0])
    yc[:7] = np.nan
    r = greml(yc, K, covariates=C, covariate_names=["c1", "c2"])
    assert r.diagnostics["n_used"] == len(y) - 7
    assert r.diagnostics["n_dropped_missing"] == 7
    _within(r, "beta_c1", 2.0)
    _within(r, "beta_c2", -1.0)


def test_session_equals_greml_for_one_grm(one):
    K, y = one
    s = GremlSession(K)
    assert s.label == "snp" and s.n == K.n
    a = s.fit(y)
    b = greml(y, K, tol=1e-4)
    assert set(a.params) == {"var_snp", "var_e", "h2_snp", "h2"}
    for name in a.params:
        est_a, se_a = a.params[name]
        est_b, se_b = b.params[name]
        assert abs(est_a - est_b) < 0.02 * se_b, name
        # the session's SEs are from the observed information, fit's from the AI matrix
        assert se_a == pytest.approx(se_b, rel=0.15), name
    many = s.fit(np.column_stack([y, y[::-1]]))
    assert len(many) == 2 and many[0].params["var_snp"] == a.params["var_snp"]


def test_session_refuses_indefinite_grm():
    rng = np.random.default_rng(3)
    _, _, Rop, _ = _rdr(rng, 200, 400)
    with pytest.raises(ValueError, match="greml"):
        GremlSession(Rop)


def test_rdr_three_components_run():
    rng = np.random.default_rng(4)
    Roo, Rpp, Rop, y = _rdr(rng, 600, 1500)
    assert np.linalg.eigvalsh(Rop.K).min() < -1e-3            # really indefinite
    r = greml(y, [Roo, Rpp, Rop])
    assert {"var_o", "var_p", "var_op", "var_e"} <= set(r.params)
    assert all(np.isfinite(e) for e, _ in r.params.values())
    assert r.diagnostics["converged"]
    _within(r, "var_o", 0.4)


def test_two_traits_names(one):
    K, y = one
    rng = np.random.default_rng(9)
    Y = np.column_stack([y, 0.5 * y + rng.standard_normal(len(y))])
    r = greml(Y, K, traits=["t1", "t2"])
    for name in ("var_snp_t1", "var_e_t2", "cov_snp_t1_t2", "cov_e_t1_t2", "h2_snp_t1", "h2_t2",
                 "rg_snp_t1_t2", "rg_e_t1_t2", "rg_g_t1_t2", "beta_intercept_t2"):
        assert name in r.params, name


def test_input_validation(one, two):
    K, y = one
    with pytest.raises(ValueError, match="reserved"):
        greml(y, K, names=["e"])
    with pytest.raises(ValueError, match="distinct"):
        greml(y, [K, K])
    shifted = GRM(K.K, K.n_sites, K.individuals + 1, "other")
    with pytest.raises(ValueError, match="same individuals"):
        greml(y, [K, shifted])
    with pytest.raises(ValueError, match="traits"):
        greml(np.column_stack([y, y]), K, traits=["a"])
