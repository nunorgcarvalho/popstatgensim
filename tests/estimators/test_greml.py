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
    truth = {"var[snp]": 0.6, "var_e": 0.4, "h2[snp]": 0.6}
    r = greml(y, K, truth=truth)
    assert r.method == "greml"
    assert set(r.params) == {"var[snp]", "var_e", "h2[snp]", "h2", "beta[intercept]"}
    for name, t in truth.items():
        _within(r, name, t)
    rows = r.compare()
    assert [row[0] for row in rows] == list(truth)
    for name, est, se, t, z in rows:
        assert z == pytest.approx((est - t) / se)
    e = r.get("h2", "snp")
    assert (e.name, e.param, e.label, e.traits) == ("h2[snp]", "h2", "snp", ())
    assert r.get("beta", "intercept").estimate == r.params["beta[intercept]"][0]
    assert r.diagnostics["solver"] == "direct" and r.diagnostics["double"] is False
    assert r.diagnostics["converged"] and r.diagnostics["n_used"] == len(y)
    assert r.versions["falconer"] and r.messages and "total" in r.timing
    json.dumps(r.to_dict())


def test_two_components_follow_labels(one, two):
    Ka, Kb, y = two
    r = greml(y, [Ka, Kb])
    assert set(r.params) == {"var[a]", "var[b]", "var_e", "h2[a]", "h2[b]", "h2", "beta[intercept]"}
    _within(r, "var[a]", 0.5)
    _within(r, "var[b]", 0.1)
    _within(r, "var_e", 0.4)
    _within(r, "h2", 0.6)
    assert r.diagnostics["components"] == ["a", "b"]
    assert "SNP counts" in r.diagnostics["enrichment"]           # why there is no enrichment
    # names= overrides labels; bare arrays get grm1, grm2
    r2 = greml(y, [Ka.K, Kb.K], names=["chr1", "chr2"])
    assert r2.get("var", "chr1").estimate == pytest.approx(r.get("var", "a").estimate, rel=1e-6)
    assert "var[grm1]" in greml(one[1], one[0].K).params


def test_enrichment_from_a_grmset_with_snp_counts(two):
    """Enrichment is Falconer's, reported for GRMs of a SNP partition given with their counts."""
    fg = pytest.importorskip("falconer.greml")
    Ka, Kb, y = two
    gs = fg.GRMSet.from_arrays([Ka.K * Ka.n_sites, Kb.K * Kb.n_sites], wt=[Ka.n_sites, Kb.n_sites])
    r = greml(y, gs, names=["a", "b"])
    assert {"enrichment[a]", "enrichment[b]"} <= set(r.params)
    assert r.get("var", "a").estimate == pytest.approx(greml(y, [Ka, Kb]).get("var", "a").estimate, rel=1e-5)
    va, vb = r.get("var", "a").estimate, r.get("var", "b").estimate
    assert r.get("enrichment", "a").estimate == pytest.approx(va / (va + vb) / 0.5, rel=1e-5)


def test_falconer_options_reach_the_solver(one):
    K, y = one
    assert GREML_DEFAULTS == {"solver": "direct"}
    r = greml(y, K, solver="chol", n_probes=30, seed=2)
    assert r.diagnostics["solver"] == "chol" and r.diagnostics["double"] is False
    assert "mc_rel" in r.diagnostics
    r64 = greml(y, K, double=True)
    assert r64.diagnostics["double"] is True


@pytest.mark.parametrize("fixture", ["one", "two", "rdr"])
def test_single_and_double_precision_agree(fixture, request):
    """Falconer's single-precision default against double=True: estimates and SEs agree to
    about 1e-6 relative (measured: at most 2e-6, the RDR cross term included), far inside
    the sampling error; log-likelihoods to about 1e-5."""
    if fixture == "rdr":
        Roo, Rpp, Rop, y = _rdr(np.random.default_rng(4), 600, 1500)
        grms = [Roo, Rpp, Rop]
    else:
        *grms, y = request.getfixturevalue(fixture)
    a, b = greml(y, grms), greml(y, grms, double=True)
    assert a.diagnostics["double"] is False and b.diagnostics["double"] is True
    assert list(a.params) == list(b.params)
    for name in a.params:
        (ea, sa), (eb, sb) = a.params[name], b.params[name]
        assert abs(ea - eb) < 1e-4 * sb, name
        assert sa == pytest.approx(sb, rel=1e-4), name
    assert a.diagnostics["logL"] == pytest.approx(b.diagnostics["logL"], abs=1e-3)


def test_covariates_and_missing_values(one):
    K, y = one
    rng = np.random.default_rng(5)
    C = rng.standard_normal((len(y), 2))
    yc = y + C @ np.array([2.0, -1.0])
    yc[:7] = np.nan
    r = greml(yc, K, covariates=C, covariate_names=["c1", "c2"])
    assert r.diagnostics["n_used"] == len(y) - 7
    assert r.diagnostics["n_dropped_missing"] == 7
    _within(r, "beta[c1]", 2.0)
    _within(r, "beta[c2]", -1.0)


def test_session_equals_greml_for_one_grm(one):
    """The eigen path and fit() agree on estimates and, both from the average information, on
    standard errors (fit() evaluates them at its last iterate before the final, sub-tolerance
    step, so they differ by about 1e-4 relative)."""
    K, y = one
    s = GremlSession(K)
    assert s.label == "snp" and s.n == K.n
    a = s.fit(y)
    b = greml(y, K)
    assert set(a.params) == {"var[snp]", "var_e", "h2[snp]", "h2"}
    for name in a.params:
        est_a, se_a = a.params[name]
        est_b, se_b = b.params[name]
        assert abs(est_a - est_b) < 1e-4 * se_b, name
        assert se_a == pytest.approx(se_b, rel=2e-3), name
    obs = s.fit(y, se="observed")
    assert obs.params["var[snp]"][0] == a.params["var[snp]"][0]
    assert obs.params["var[snp]"][1] == pytest.approx(a.params["var[snp]"][1], rel=0.15)
    many = s.fit(np.column_stack([y, y[::-1]]))
    assert len(many) == 2 and many[0].params["var[snp]"] == a.params["var[snp]"]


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
    assert {"var[o]", "var[p]", "var[op]", "var_e"} <= set(r.params)
    assert all(np.isfinite(e) for e, _ in r.params.values())
    assert r.diagnostics["converged"]
    _within(r, "var[o]", 0.4)
    assert "indefinite" in r.diagnostics["enrichment"] or "SNP counts" in r.diagnostics["enrichment"]


def test_two_traits_names(one):
    K, y = one
    rng = np.random.default_rng(9)
    Y = np.column_stack([y, 0.5 * y + rng.standard_normal(len(y))])
    r = greml(Y, K, traits=["t1", "t2"])
    for name in ("var[snp](t1)", "var_e(t2)", "cov[snp](t1,t2)", "cov_e(t1,t2)", "h2[snp](t1)",
                 "h2(t2)", "rg[snp](t1,t2)", "rg_e(t1,t2)", "rg_g(t1,t2)", "beta[intercept](t2)"):
        assert name in r.params, name
    e = r.get("rg", "snp", ("t1", "t2"))
    assert e.name == "rg[snp](t1,t2)" and e.traits == ("t1", "t2")
    assert r.get("h2", None, "t1").name == "h2(t1)"


def test_labels_and_trait_names_are_any_string(one, two):
    """No reserved labels: "e", "g", "liab" and names with dots stay apart from var_e, rg_g, ..."""
    Ka, Kb, yab = two
    r = greml(yab, [Ka, Kb], names=["e", "a.b c"])
    assert {"var[e]", "var_e", "var[a.b c]", "h2[e]"} <= set(r.params)
    assert r.get("var", "e").estimate != r.get("var_e").estimate
    K, y = one
    Y = np.column_stack([y, y + np.random.default_rng(1).standard_normal(len(y))])
    r2 = greml(Y, K, names=["g"], traits=["x.1", "x 2"])
    assert {"rg[g](x.1,x 2)", "rg_g(x.1,x 2)"} <= set(r2.params)


def test_input_validation(one, two):
    K, y = one
    with pytest.raises(ValueError, match="distinct"):
        greml(y, [K, K])
    with pytest.raises(ValueError, match="non-empty"):
        greml(y, K, names=[""])
    shifted = GRM(K.K, K.n_sites, K.individuals + 1, "other")
    with pytest.raises(ValueError, match="same individuals"):
        greml(y, [K, shifted])
    with pytest.raises(ValueError, match="traits"):
        greml(np.column_stack([y, y]), K, traits=["a"])
