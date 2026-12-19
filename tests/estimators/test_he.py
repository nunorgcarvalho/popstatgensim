"""Haseman-Elston regression through Falconer (falconer.he): the wrapper against a dense double-
precision reference of the moment equations and both standard errors, names, cohort inputs and
calibration. Falconer holds the GRMs in single precision, so estimates and standard errors match
the double-precision reference to about 1e-6 relative; the tolerances below are 1e-5 relative
(plus a small absolute term for quantities near zero)."""

import json

import numpy as np
import pytest

pytest.importorskip("falconer")

from helpers import estimator_sims as S

from popstatgensim.cohort import GRM  # noqa: E402
from popstatgensim.estimators import he  # noqa: E402

RTOL, ATOL = 1e-5, 1e-7


def _sym_power(S, power, floor=0.0):
    """Symmetric matrix power of a PSD matrix through its eigendecomposition."""
    w, U = np.linalg.eigh((S + S.T) / 2)
    return (U * np.maximum(w, floor) ** power) @ U.T


def _reference(y, Ks, C, diagonal, block, corrected=True):
    r"""Dense O(n^2) per-pair reference of he(): estimates and delete-a-block jackknife SEs.

    corrected=False: the plain delete-one-block jackknife of the individuals (a pair with its
    members in two blocks leaves with either block, so its term is counted twice in the
    covariance of the delete-one values).  corrected=True (the default of he): the second
    count is removed.  With $v_{bb'}$ the moment residual of the pairs across blocks b and b',
    $v_a = \sum_{i \in b, j \in b'} 2 A_{a,ij} (r_i r_j - \sum_k \theta_k K_{k,ij})$ (the
    identity equation has no cross pairs), the covariance of the variance components is
    $R - \frac{B-1}{B} M^{-1} (\sum_{b<b'} v_{bb'} v_{bb'}^\top) M^{-\top}$ with R the plain
    one.  The delete-one values are moved (about their mean) by the symmetric map A with
    $A R A = C$ (the least-moving one, $R^{-1/2} (R^{1/2} C R^{1/2})^{1/2} R^{-1/2}$) so that
    the shares and h2 are jackknifed from those values.  Returns (estimates, SEs)."""
    n = len(y)
    C1 = np.ones((n, 1)) if C is None else np.column_stack([np.ones(n), C])
    Q, _ = np.linalg.qr(C1)
    P = np.eye(n) - Q @ Q.T
    r = P @ y
    tests = [K if diagonal else K - np.diag(np.diag(K)) for K in Ks] + [np.eye(n)]
    models = list(Ks) + [np.eye(n)]
    Wq = [np.outer(r, r) * A for A in tests]
    WM = [[(P @ A @ P) * B for B in models] for A in tests]
    nk = len(Ks)

    def mats(keep):
        sel = np.ix_(keep, keep)
        q = np.array([W[sel].sum() for W in Wq])
        M = np.array([[W[sel].sum() for W in row] for row in WM])
        return M, q

    def derived(th):
        return np.concatenate([th, th[:-1] / th.sum(), [th[:-1].sum() / th.sum()]])

    M, q = mats(np.ones(n, bool))
    th = np.linalg.solve(M, q)
    est = derived(th)
    B = block.max() + 1
    loo = np.array([np.linalg.solve(*mats(block != b)) for b in range(B)])
    p = nk + 1
    mu = loo.mean(0)
    Rcov = (B - 1) / B * (loo - mu).T @ (loo - mu)
    if not corrected:
        jk = np.array([derived(t) for t in loo])
        return est, np.sqrt((B - 1) / B * ((jk - jk.mean(0)) ** 2).sum(0))
    # cross-block pair residuals
    E = np.outer(r, r) - sum(t * K for t, K in zip(th[:nk], Ks))
    v = np.zeros((B, B, p))
    for b in range(B):
        for c in range(B):
            if b != c:
                ib, ic = np.flatnonzero(block == b), np.flatnonzero(block == c)
                for a in range(nk):
                    v[b, c, a] = 2 * (tests[a][np.ix_(ib, ic)] * E[np.ix_(ib, ic)]).sum()
    S = sum(np.outer(v[b, c], v[b, c]) for b in range(B) for c in range(b + 1, B))
    Minv = np.linalg.inv(M)
    Ccov = Rcov - (B - 1) / B * Minv @ S @ Minv.T
    Ccov = _sym_power(Ccov, 1, floor=1e-7 * np.trace(Rcov))
    Rh, Rih = _sym_power(Rcov, 0.5), _sym_power(Rcov, -0.5)
    Amap = Rih @ _sym_power(Rh @ Ccov @ Rh, 0.5) @ Rih
    mapped = mu + (loo - mu) @ Amap
    jk = np.array([derived(t) for t in mapped])
    return est, np.sqrt((B - 1) / B * ((jk - jk.mean(0)) ** 2).sum(0))


@pytest.fixture(scope="module")
def small():
    rng = np.random.default_rng(21)
    n, m = 90, 300
    G, p = S.genotypes(rng, n, m)
    X = S.standardize(G, p)
    Xa, Xb = X[:, :150], X[:, 150:]
    y = S.phenotype(rng, [Xa, Xb], [0.4, 0.2], 0.4) + 1.0
    C = rng.standard_normal((n, 2))
    return S.grm(Xa, "a"), S.grm(Xb, "b"), y + C @ [0.5, -0.3], C


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("with_cov", [False, True])
def test_matches_dense_reference(small, diagonal, with_cov):
    Ka, Kb, y, C = small
    C = C if with_cov else None
    r = he(y, [Ka, Kb], covariates=C, diagonal=diagonal, se="jackknife", n_blocks=9, chunk_rows=17)
    block = np.arange(len(y)) * 9 // len(y)
    est, se = _reference(y, [Ka.K, Kb.K], C, diagonal, block)
    _, se_plain = _reference(y, [Ka.K, Kb.K], C, diagonal, block, corrected=False)
    # the plain delete-one-block jackknife is kept on the result and matches the old reference
    raw = r.raw.jackknife_raw
    B = raw.shape[0]
    assert np.allclose(np.sqrt((B - 1) / B * ((raw - raw.mean(0)) ** 2).sum(0))[:3], se_plain[:3],
                       rtol=RTOL, atol=ATOL)
    assert np.all(se[:3] < se_plain[:3])                  # the correction lowers the SEs
    names = ["var[a]", "var[b]", "var_e", "h2[a]", "h2[b]", "h2"]
    assert list(r.params) == names
    assert np.allclose([r.params[k][0] for k in names], est, rtol=RTOL, atol=ATOL)
    assert np.allclose([r.params[k][1] for k in names], se, rtol=RTOL, atol=ATOL)
    assert r.diagnostics["n_blocks"] == 9 and r.diagnostics["diagonal"] is diagonal
    assert r.diagnostics["se"] == "jackknife" and r.raw.se_method == "jackknife"
    assert r.diagnostics["n_covariates"] == (3 if with_cov else 1)
    json.dumps(r.to_dict())


@pytest.mark.parametrize("diagonal", [False, True])
def test_sandwich_matches_dense_reference(small, diagonal):
    """Cov(theta) = M^-1 Cov(q) M^-T with Cov(q_a, q_b) = 2 tr(P A_a P V P A_b P V)."""
    Ka, Kb, y, C = small
    n = len(y)
    r = he(y, [Ka, Kb], covariates=C, diagonal=diagonal, n_probes=0)
    C1 = np.column_stack([np.ones(n), C])
    Q, _ = np.linalg.qr(C1)
    P = np.eye(n) - Q @ Q.T
    Ks = [Ka.K, Kb.K]
    tests = [K if diagonal else K - np.diag(np.diag(K)) for K in Ks] + [np.eye(n)]
    models = Ks + [np.eye(n)]
    M = np.array([[np.trace(P @ A @ P @ B) for B in models] for A in tests])
    th = np.array([r.params[k][0] for k in ("var[a]", "var[b]", "var_e")])
    V = sum(t * B for t, B in zip(th, models))
    Cq = np.array([[2 * np.trace(P @ A @ P @ V @ P @ B @ P @ V) for B in tests] for A in tests])
    cov = np.linalg.inv(M) @ Cq @ np.linalg.inv(M).T
    assert np.allclose(r.diagnostics["cov_theta"], cov, rtol=RTOL, atol=ATOL * np.abs(cov).max())
    assert np.allclose([r.params[k][1] for k in ("var[a]", "var[b]", "var_e")], np.sqrt(np.diag(cov)),
                       rtol=RTOL)
    # delta method for h2[a] = var[a] / total
    tot = th.sum()
    g = np.array([1 / tot - th[0] / tot**2, -th[0] / tot**2, -th[0] / tot**2])
    assert r.get("h2", "a").se == pytest.approx(np.sqrt(g @ cov @ g), rel=RTOL)
    assert r.diagnostics["se"] == "sandwich" and r.diagnostics["se_detail"] == "sandwich (exact)"


def test_default_sandwich_uses_probes_close_to_exact(small):
    """The default sandwich estimates its traces with 200 random probes (seed 0); its standard
    errors stay within 3% of the exact ones (0.2% at scale, a few times that at n = 90) and
    the estimates are untouched."""
    Ka, Kb, y, C = small
    d = he(y, [Ka, Kb], covariates=C)
    e = he(y, [Ka, Kb], covariates=C, n_probes=0)
    assert d.diagnostics["se_detail"] == "sandwich (200 probes)" and d.diagnostics["se_probes"] == 200
    assert e.diagnostics["se_detail"] == "sandwich (exact)"
    for k in d.params:
        assert d.params[k][0] == pytest.approx(e.params[k][0], rel=RTOL)
        assert d.params[k][1] == pytest.approx(e.params[k][1], rel=0.03)
    again = he(y, [Ka, Kb], covariates=C)
    # seed 0 is fixed; threaded BLAS may differ at ~1e-16 (user tolerance 1e-13)
    assert np.allclose(again.diagnostics["cov_theta"], d.diagnostics["cov_theta"], rtol=1e-12, atol=0)


def test_groups_stay_in_one_block(small):
    Ka, _, y, _ = small
    n = len(y)
    rng = np.random.default_rng(0)
    groups = rng.permutation(np.repeat(np.arange(n // 3), 3))       # families of three, shuffled
    r = he(y, Ka, groups=groups, se="jackknife", n_blocks=10)
    _, code = np.unique(groups, return_inverse=True)
    block = code * 10 // (n // 3)
    est, se = _reference(y, [Ka.K], None, False, block)
    assert np.allclose([r.params[k][0] for k in ("var[a]", "var_e")], est[:2], rtol=RTOL)
    assert np.allclose([r.params[k][1] for k in ("var[a]", "var_e")], se[:2], rtol=RTOL)
    with pytest.raises(ValueError, match="jackknife"):
        he(y, Ka, groups=groups)                                     # groups need the jackknife


def test_single_grm_is_classic_cross_product_regression(small):
    """One GRM, intercept only: var[a] is the no-intercept regression of r_i r_j on K_ij (i<j)
    corrected for the projection; check against that regression to O(1/n)."""
    Ka, _, y, _ = small
    r = he(y, Ka)
    yc = y - y.mean()
    iu = np.triu_indices(len(y), 1)
    x, z = Ka.K[iu], np.outer(yc, yc)[iu]
    slope = (x @ z) / (x @ x)
    assert r.params["var[a]"][0] == pytest.approx(slope, abs=0.1 * r.params["var[a]"][1])


def test_missing_values_and_validation(small):
    Ka, Kb, y, _ = small
    y2 = y.copy()
    y2[[3, 50]] = np.nan
    r = he(y2, [Ka, Kb])
    keep = np.isfinite(y2)
    r_ref = he(y[keep], [Ka.subset(Ka.individuals[keep]), Kb.subset(Kb.individuals[keep])])
    assert r.params["var[a]"] == pytest.approx(r_ref.params["var[a]"], rel=RTOL)
    assert r.diagnostics["n_used"] == len(y) - 2 and "dropped" in r.messages[0]
    with pytest.raises(ValueError, match="one phenotype"):
        he(np.column_stack([y, y]), Ka)
    with pytest.raises(ValueError, match="individuals"):
        he(y[:-1], Ka)


def test_agrees_with_greml():
    pytest.importorskip("falconer")
    from popstatgensim.estimators import greml

    rng = np.random.default_rng(23)
    G, p = S.genotypes(rng, 800, 1600)
    X = S.standardize(G, p)
    y = S.phenotype(rng, [X], [0.5], 0.5)
    K = S.grm(X)
    a, b = he(y, K, truth={"var[snp]": 0.5}), greml(y, K)
    assert set(a.params) == {"var[snp]", "var_e", "h2[snp]", "h2"}
    for name in ("var[snp]", "var_e", "h2[snp]"):
        assert abs(a.params[name][0] - b.params[name][0]) < 5 * a.params[name][1], name
    # HE is less efficient than REML
    assert a.get("var", "snp").se > b.get("var", "snp").se
    assert a.compare()[0][0] == "var[snp]"
    assert a.versions["falconer"] and a.method == "he"


@pytest.mark.slow
def test_standard_errors_are_calibrated():
    """Over replicate phenotypes on one GRM: the mean sandwich SE matches the SD of the
    estimates; the jackknife over individuals is conservative (documented), never small."""
    rng = np.random.default_rng(29)
    n, m, R = 500, 1000, 300
    G, p = S.genotypes(rng, n, m)
    X = S.standardize(G, p)
    K = GRM(X @ X.T / m, m)
    est, se_sw, se_jk = [], [], []
    for _ in range(R):
        y = S.phenotype(rng, [X], [0.5], 0.5)
        r = he(y, K)
        est.append(r.params["var[snp]"][0])
        se_sw.append(r.params["var[snp]"][1])
        se_jk.append(he(y, K, se="jackknife", n_blocks=50).params["var[snp]"][1])
    est = np.array(est)
    sd = est.std(ddof=1)
    # the SD of R = 300 estimates is known to ~4%; 20% is 5 of its standard errors
    assert np.mean(se_sw) == pytest.approx(sd, rel=0.2)
    assert np.mean(se_jk) > 0.8 * sd
    assert abs(est.mean() - 0.5) < 5 * sd / np.sqrt(R)
