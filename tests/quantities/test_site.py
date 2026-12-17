"""popstatgensim.quantities.site: site-level variables and statistics against dense computations."""

from __future__ import annotations

import json

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.population.relations import enumerate_relation
from popstatgensim.quantities import site as S
from popstatgensim.quantities.bundles import am_quantities
from popstatgensim.traits.truth import additive_effects


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.6, n_causal=50), psg.Noise(var=0.4))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.5), partners=psg.Partners(q=[1.0]),
                        offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.uniform(160, n_chrom=4, morgans=4.0),
                          founders=psg.founders.Independent(n=300), traits=arch, mating=mating,
                          seed=11).run(3)


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort()


@pytest.fixture(scope="module")
def dense(pop, cohort):
    """Everything a dense direct computation needs, for the latest generation."""
    ids = np.asarray(cohort.idx)
    hap = pop.genome.haplotypes(ids).astype(float)               # (n, 2, M)
    p = np.asarray(pop.p0)
    sites, b = additive_effects(pop.architecture, "y")
    beta = np.zeros(p.size)
    beta[sites] = b
    h = np.einsum("nuk,k->nu", hap - p, beta)
    y = pop.values.get("y", None, individuals=ids)
    g = pop.values.get("y", "additive", individuals=ids)
    return dict(ids=ids, hap=hap, G=hap.sum(1), p=p, beta=beta, causal=sites, h=h, y=y, g=g,
                het=2 * p * (1 - p))


def per_site(m):
    assert m.index["name"] == "site"
    return np.asarray(m.value), np.asarray(m.index["labels"])


# -- genotype variables, by=site -------------------------------------------------------------------

def test_genotype_variables_at_the_reference_frequency(pop, cohort, dense):
    G, hap, p = dense["G"], dense["hap"], dense["p"]
    poly = (p > 0) & (p < 1)
    cases = {
        "G": G, "x": G - 2 * p, "G_m": hap[:, 0], "G_p": hap[:, 1],
        "x_m": hap[:, 0] - p, "x_p": hap[:, 1] - p,
        "x_std": np.where(poly, (G - 2 * p) / np.sqrt(np.where(poly, 2 * p * (1 - p), 1)), 0.0),
        "x_m_std": np.where(poly, (hap[:, 0] - p) / np.sqrt(np.where(poly, 2 * p * (1 - p), 1)), 0.0),
    }
    for name, X in cases.items():
        m_mean = Q.measure(pop, f"mean({name}; by=site)", cohort)
        m_var = Q.measure(pop, f"var({name}; by=site)", cohort)
        v, sites = per_site(m_mean)
        assert sites.tolist() == list(range(p.size))
        np.testing.assert_allclose(v, X.mean(0), atol=1e-12, err_msg=name)
        np.testing.assert_allclose(per_site(m_var)[0], X.var(0), atol=1e-12, err_msg=name)
    assert m_mean.se_method == "analytic" and m_mean.n_units[0] == dense["ids"].size


def test_x_std_uses_the_reference_frequency_not_the_sample_frequency(pop, cohort, dense):
    view = GenotypeView(pop.genome, dense["ids"])
    ours = np.asarray(Q.measure(pop, "mean(x_std; by=site)", cohort).value)
    p_in = view.freq
    het_in = np.sqrt(2 * p_in * (1 - p_in))
    keep = (p_in > 0) & (p_in < 1) & (dense["p"] > 0) & (dense["p"] < 1)
    z_in = np.zeros(p_in.size)
    z_in[keep] = ((dense["G"] - 2 * p_in) / np.where(keep, het_in, 1))[:, keep].mean(0)
    assert np.allclose(z_in, 0, atol=1e-10)                       # in-sample standardization centers
    assert np.abs(ours[keep]).max() > 1e-3                        # the reference frequency does not
    # the writeup's standardized genotype has variance 1/2 per allele only at the reference frequency
    v = np.asarray(Q.measure(pop, "var(x_m_std; by=site)", cohort).value)
    poly = (dense["p"] > 0) & (dense["p"] < 1)
    assert np.abs(v[poly].mean() - 0.5) < 0.1


def test_by_site_over_chosen_sites_and_where(pop, cohort, dense):
    m = Q.measure(pop, "mean(G; by=site, sites=causal)", cohort)
    v, sites = per_site(m)
    assert sites.tolist() == dense["causal"].tolist()
    np.testing.assert_allclose(v, dense["G"][:, dense["causal"]].mean(0), atol=1e-12)
    m = Q.measure(pop, "mean(G; by=site, sites=[3, 7, 9], where=sex == 0)", cohort)
    sex = np.asarray(pop.individuals.sex)[dense["ids"]]
    np.testing.assert_allclose(m.value, dense["G"][sex == 0][:, [3, 7, 9]].mean(0), atol=1e-12)
    assert Q.measure(pop, "mean(G; by=site, sites=[3, 7, 9])", cohort).index["labels"] == [3, 7, 9]


def test_slope_of_allele_on_parental_alleles_by_site(pop):
    c = pop.cohort(generations=[-1])
    ids = np.asarray(c.idx)
    par = pop.individuals.parents_of(ids)
    ok = (par >= 0).all(axis=1)
    ids, par = ids[ok], par[ok]
    hap = pop.genome.haplotypes(ids).astype(float)
    hm = pop.genome.haplotypes(par[:, 0]).astype(float)
    p = np.asarray(pop.p0)
    m = Q.measure(pop, "slope(x_m ~ x_m[mother] + x_p[mother]; by=site, sites=[5, 40])", c)
    assert m.index["name"] == ["site", "coefficient"]
    for k, site in enumerate((5, 40)):
        X = np.column_stack([np.ones(ids.size), hm[:, 0, site] - p[site], hm[:, 1, site] - p[site]])
        beta, *_ = np.linalg.lstsq(X, hap[:, 0, site] - p[site], rcond=None)
        np.testing.assert_allclose(m.value[3 * k:3 * k + 3], beta, atol=1e-9)


# -- the pair variable A -----------------------------------------------------------------------

def _dense_A(pop, ids, sites=None):
    G = pop.genome.genotypes(ids).astype(float)
    p = np.asarray(pop.p0)
    keep = (p > 0) & (p < 1)
    if sites is not None:
        mask = np.zeros(p.size, dtype=bool)
        mask[sites] = True
        keep &= mask
    X = (G[:, keep] - 2 * p[keep]) / np.sqrt(2 * p[keep] * (1 - p[keep]))
    return X @ X.T / keep.sum()


def test_A_matches_the_dense_grm_at_the_reference_frequency(pop, cohort, dense):
    ids = dense["ids"]
    A = _dense_A(pop, np.arange(pop.individuals.n))
    two = pop.cohort(generations=[-2, -1])
    for rel, c in (("full_siblings", cohort), ("parent_offspring", two)):
        pairs = enumerate_relation(pop.pedigree, rel, np.asarray(c.idx))
        assert len(pairs) > 50
        m = Q.measure(pop, f"mean(A; pairs={rel}, symmetrize=false, members=both)", c)
        assert m.value == pytest.approx(A[pairs[:, 0], pairs[:, 1]].mean(), abs=1e-12)
    m = Q.measure(pop, "mean(A; pairs=self)", cohort)
    assert m.value == pytest.approx(np.diag(A)[ids].mean(), abs=1e-12)
    # restricted to the causal sites, and to a list of sites
    pairs = enumerate_relation(pop.pedigree, "full_siblings", ids)
    A_c = _dense_A(pop, np.arange(pop.individuals.n), dense["causal"])
    m = Q.measure(pop, "mean(A; pairs=full_siblings, symmetrize=false, sites=causal)", cohort)
    assert m.value == pytest.approx(A_c[pairs[:, 0], pairs[:, 1]].mean(), abs=1e-12)
    m = Q.measure(pop, "var(A; pairs=full_siblings, symmetrize=false, sites=[0, 1, 2, 3, 4, 5, 6, 7])", cohort)
    A_s = _dense_A(pop, np.arange(pop.individuals.n), np.arange(8))
    assert m.value == pytest.approx(A_s[pairs[:, 0], pairs[:, 1]].var(), abs=1e-12)


def test_A_of_full_siblings_is_one_half_on_average_and_the_additive_component_resolves_by_its_own_name(pop, cohort):
    assert Q.measure(pop, "mean(A; pairs=full_siblings)", cohort).value == pytest.approx(0.5, abs=0.05)
    assert Q.measure(pop, "var(additive)", cohort).value == Q.measure(pop, "var(g)", cohort).value


# -- individual variables h_m, h_p ---------------------------------------------------------------

def test_h_m_h_p_are_the_haplotype_values_and_sum_to_g(pop, cohort, dense):
    ids = dense["ids"]
    np.testing.assert_allclose(Q.values(pop, "h_m", ids), dense["h"][:, 0], atol=1e-10)
    np.testing.assert_allclose(Q.values(pop, "h_p", ids), dense["h"][:, 1], atol=1e-10)
    np.testing.assert_allclose(Q.values(pop, "h_m + h_p", ids), dense["g"], atol=1e-10)
    assert Q.measure(pop, "cov(h_m, h_p)", cohort).value == pytest.approx(
        np.cov(dense["h"][:, 0], dense["h"][:, 1], ddof=0)[0, 1], abs=1e-12)
    assert Q.needs("var(h_m)") == {"haplotypes", "effects"}


# -- cohort-level site variables ---------------------------------------------------------------------

def _ctx(pop, cohort):
    return Q.QuantityContext(pop, cohort)


def test_p_now_and_site_parameters(pop, cohort, dense):
    sites = np.arange(dense["p"].size)
    ctx = _ctx(pop, cohort)
    f = lambda name, t=None: Q.VARIABLES[name].fn(ctx, t, sites, {})          # noqa: E731
    np.testing.assert_allclose(f("p_now"), dense["G"].mean(0) / 2, atol=1e-14)
    np.testing.assert_allclose(f("p"), dense["p"])
    np.testing.assert_allclose(f("q"), 1 - dense["p"])
    np.testing.assert_allclose(f("beta", "y"), dense["beta"])
    np.testing.assert_allclose(f("beta_std", "y"), dense["beta"] * np.sqrt(dense["het"]))
    np.testing.assert_array_equal(f("is_causal", "y"), dense["beta"] != 0)
    np.testing.assert_array_equal(f("site"), sites)


def test_gamma_is_the_allelic_slope(pop, cohort, dense):
    sites = np.arange(dense["p"].size)
    ctx = _ctx(pop, cohort)
    y = dense["y"] - dense["y"].mean()
    hap = dense["hap"]
    xm, xp = hap[:, 0] - hap[:, 0].mean(0), hap[:, 1] - hap[:, 1].mean(0)
    cm, cp = (xm * y[:, None]).mean(0), (xp * y[:, None]).mean(0)
    vm, vp = (xm ** 2).mean(0), (xp ** 2).mean(0)
    ok = (vm > 0) & (vp > 0)
    g = Q.VARIABLES["gamma"].fn(ctx, "y", sites, {})
    np.testing.assert_allclose(g[ok], ((cm + cp) / (vm + vp))[ok], atol=1e-12)
    np.testing.assert_allclose(Q.VARIABLES["gamma_m"].fn(ctx, "y", sites, {})[ok], (cm / vm)[ok], atol=1e-12)
    np.testing.assert_allclose(Q.VARIABLES["gamma_p"].fn(ctx, "y", sites, {})[ok], (cp / vp)[ok], atol=1e-12)
    assert np.isnan(g[~ok]).all()
    # the same slope through the algebra, one allele at a time
    c = np.asarray(Q.measure(pop, "cov(x_m, y; by=site)", cohort).value)
    v = np.asarray(Q.measure(pop, "var(x_m; by=site)", cohort).value)
    np.testing.assert_allclose((c / v)[ok], (cm / vm)[ok], atol=1e-10)
    # gamma has no se of its own; summed over the sites it is a plain statistic
    assert Q.measure(pop, "sum(gamma; over=sites, trait=y)", cohort).se_method == "none"


def test_D_diagonals_and_reduced_forms(pop, cohort, dense):
    sites = np.arange(dense["p"].size)
    ctx = _ctx(pop, cohort)
    hap, beta = dense["hap"], dense["beta"]
    mc, pc = hap[:, 0] - hap[:, 0].mean(0), hap[:, 1] - hap[:, 1].mean(0)
    n = mc.shape[0]
    Dm, Dp = mc.T @ mc / n, pc.T @ pc / n                          # gametic, maternal and paternal
    Dx = mc.T @ pc / n                                              # D_{k/l} = Cov[x_m_k, x_p_l]
    D_gam, D_non = 0.5 * (Dm + Dp), 0.5 * (Dx + Dx.T)
    f = lambda name: Q.VARIABLES[name].fn(ctx, "y", sites, {})      # noqa: E731
    np.testing.assert_allclose(f("D_gametic"), np.diag(D_gam), atol=1e-13)
    np.testing.assert_allclose(f("D_nongametic"), np.diag(Dx), atol=1e-13)
    np.testing.assert_allclose(f("D_gametic_beta"), D_gam @ beta, atol=1e-12)
    np.testing.assert_allclose(f("D_nongametic_beta"), D_non @ beta, atol=1e-12)
    # the sums the writeup needs: sum_k beta_k sum_l beta_l D_{k/l} = Cov[h_m, h_p]
    m = Q.measure(pop, "sum(beta * D_nongametic_beta; over=sites, trait=y)", cohort)
    assert m.value == pytest.approx(beta @ D_non @ beta, rel=1e-10)
    assert m.value == pytest.approx(Q.measure(pop, "cov(h_m, h_p)", cohort).value, rel=1e-9)
    # and the equilibrium drag term sum beta_k^2 D_{k/k}
    m = Q.measure(pop, "sum(beta**2 * D_nongametic; over=sites, trait=y)", cohort)
    assert m.value == pytest.approx((beta ** 2) @ np.diag(Dx), rel=1e-10)


def test_D_matrix_function_and_the_materialization_limit(pop, cohort, dense):
    hap = dense["hap"]
    mc, pc = hap[:, 0] - hap[:, 0].mean(0), hap[:, 1] - hap[:, 1].mean(0)
    n = mc.shape[0]
    s = [2, 9, 30, 31]
    for kind, D in (("gametic", 0.5 * (mc.T @ mc + pc.T @ pc) / n),
                    ("nongametic", 0.25 * (mc.T @ pc + pc.T @ mc + (mc.T @ pc).T + (pc.T @ mc).T) / n)):
        m = Q.measure(pop, f"D_matrix(; kind={kind}, sites=[2, 9, 30, 31])", cohort)
        want = {f"{s[k]},{s[l]}": D[s[k], s[l]] for k in range(4) for l in range(k, 4)}
        assert m.index["labels"] == list(want)
        np.testing.assert_allclose(m.value, list(want.values()), atol=1e-12)
    m = Q.measure(pop, "D_matrix(; sites=sample(6), seed_key=1)", cohort)
    assert len(m.value) == 21
    old = S.MAX_MATRIX_ENTRIES
    try:
        S.MAX_MATRIX_ENTRIES = 100
        with pytest.raises(ValueError, match="would build 256 entries"):
            Q.measure(pop, "D_matrix(; sites=sample(16))", cohort)
    finally:
        S.MAX_MATRIX_ENTRIES = old


def test_ld_score_and_mean_ld_score_over_all_pairs(pop, cohort, dense):
    G = dense["G"]
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.nan_to_num(np.corrcoef(G, rowvar=False))
    ell = (R ** 2).sum(1)
    ctx = _ctx(pop, cohort)
    sites = np.arange(G.shape[1])
    np.testing.assert_allclose(Q.VARIABLES["ld_score"].fn(ctx, None, sites, {}), ell, atol=1e-10)
    m = Q.measure(pop, "mean_ld_score", cohort)
    assert m.value == pytest.approx(ell.mean(), rel=1e-10) and m.se_method == "none"
    # sampling the rows k keeps the columns k' at every site
    s = S.resolve_sites(ctx, None, "sample(25)", {"seed_key": 4})
    m = Q.measure(pop, "mean_ld_score(; sites=sample(25), seed_key=4)", cohort)
    assert m.value == pytest.approx(ell[s].mean(), rel=1e-10)
    # block-wise decoding gives the same answer as one block
    old = S.MAX_BLOCK_CELLS
    try:
        S.MAX_BLOCK_CELLS = 5000
        ctx2 = _ctx(pop, cohort)
        np.testing.assert_allclose(Q.VARIABLES["ld_score"].fn(ctx2, None, sites, {}), ell, atol=1e-10)
        assert Q.measure(pop, "mean(G; by=site)", cohort).value == pytest.approx(
            list(G.mean(0)), abs=1e-12)
    finally:
        S.MAX_BLOCK_CELLS = old


# -- over=sites: the stopgaps as algebra -------------------------------------------------------------

def test_genic_variance_at_the_reference_and_current_frequencies(pop, cohort, dense):
    p, beta, c = dense["p"], dense["beta"], dense["causal"]
    m = Q.measure(pop, "sum(2*p*q*beta**2; over=sites, sites=causal, trait=y)", cohort)
    assert m.value == pytest.approx((2 * p * (1 - p) * beta ** 2).sum(), rel=1e-12)
    assert m.se_method == "exact" and m.se == 0 and m.n_units == c.size
    p_now = dense["G"].mean(0) / 2
    m = Q.measure(pop, "sum(2*p_now*(1 - p_now)*beta**2; over=sites, sites=causal, trait=y)", cohort)
    assert m.value == pytest.approx((2 * p_now * (1 - p_now) * beta ** 2).sum(), rel=1e-12)
    assert m.se_method == "none"
    # the same value over all sites (beta is 0 off the causal sites)
    m_all = Q.measure(pop, "sum(2*p_now*(1 - p_now)*beta**2; over=sites, trait=y)", cohort)
    assert m_all.value == pytest.approx(m.value, rel=1e-12)


def test_effective_number_of_variants_and_fourth_moment(pop, cohort, dense):
    bs = dense["beta"] * np.sqrt(dense["het"])
    assert Q.measure(pop, "sum(beta_std**4; over=sites, sites=causal, trait=y)", cohort).value == \
        pytest.approx((bs ** 4).sum(), rel=1e-12)
    m = Q.measure(pop, "M_e(; trait=y)", cohort)
    assert m.value == pytest.approx((bs ** 2).sum() ** 2 / (bs ** 4).sum(), rel=1e-12)
    assert m.se_method == "exact"
    assert Q.measure(pop, "M_e", cohort).value == m.value          # the only trait is used


def test_hardy_weinberg_departure_terms(pop, cohort, dense):
    hap, beta, c = dense["hap"], dense["beta"], dense["causal"]
    cov = ((hap[:, 0] - hap[:, 0].mean(0)) * (hap[:, 1] - hap[:, 1].mean(0))).mean(0)
    a_kk = cov / dense["het"]
    sel = "over=sites, sites=causal, trait=y"
    assert Q.measure(pop, f"sum(beta**2 * D_nongametic; {sel})", cohort).value == \
        pytest.approx((beta[c] ** 2 * cov[c]).sum(), rel=1e-10)
    assert Q.measure(pop, f"mean(D_nongametic / (2*p*q); {sel}, where=p*q > 0)", cohort).value == \
        pytest.approx(a_kk[c].mean(), rel=1e-10)
    assert Q.measure(pop, f"quantile(abs(D_nongametic / (2*p*q)); p=1, {sel}, where=p*q > 0)",
                     cohort).value == pytest.approx(np.abs(a_kk[c]).max(), rel=1e-10)


def test_drift_requests_match_a_dense_computation(pop, cohort, dense):
    from popstatgensim.quantities.bundles import drift_requests, drift_summary

    ms = {m.id: m for m in Q.evaluate(pop, cohort, drift_requests())}
    d = drift_summary(ms)
    p, f = dense["p"], dense["G"].mean(0) / 2
    het_now, het_base = np.mean(2 * f * (1 - f)), np.mean(2 * p * (1 - p))
    ok = p > 0
    sd_now, sd_base = np.sqrt(2 * f * (1 - f)), np.sqrt(2 * p * (1 - p))
    want = {
        "rel_dhet": het_now / het_base - 1, "mean_het_now": het_now, "mean_het_base": het_base,
        "mean_abs_dp": np.abs(f - p).mean(), "max_abs_dp": np.abs(f - p).max(),
        "mean_rel_dp": (np.abs(f - p)[ok] / p[ok]).mean(), "max_rel_dp": (np.abs(f - p)[ok] / p[ok]).max(),
        "mean_rel_dsd": (np.abs(sd_now - sd_base) / np.where(sd_base > 0, sd_base, 1))[sd_base > 0].mean(),
        "max_rel_dsd": (np.abs(sd_now - sd_base) / np.where(sd_base > 0, sd_base, 1))[sd_base > 0].max(),
        "n_lost": int(((f == 0) | (f == 1)).sum()), "n_lost_base": int(((p == 0) | (p == 1)).sum()),
        "M": p.size,
    }
    assert list(d) == list(want)
    for k, v in want.items():
        assert d[k] == pytest.approx(v, rel=1e-10, abs=1e-14), k
    # the bundle carries the same numbers
    am = am_quantities(pop, "y")
    assert am.drift["mean_abs_dp"] == pytest.approx(want["mean_abs_dp"], rel=1e-10)
    assert am.drift["n_lost"] == want["n_lost"] and isinstance(am.drift["M"], int)
    assert am.genic_V_A == pytest.approx((dense["het"] * dense["beta"] ** 2).sum(), rel=1e-12)


def test_over_sites_statistics_and_labels(pop, cohort, dense):
    m = Q.measure(pop, "count(; over=sites, where=is_causal, trait=y)", cohort)
    assert m.value == dense["causal"].size
    m = Q.measure(pop, "mean(p; over=sites, by=is_causal, trait=y)", cohort)
    assert m.index["name"] == "is_causal" and m.index["labels"] == [0, 1]
    p, causal = dense["p"], dense["beta"] != 0
    np.testing.assert_allclose(m.value, [p[~causal].mean(), p[causal].mean()], atol=1e-14)
    m = Q.measure(pop, "slope(beta_std ~ p; over=sites, trait=y)", cohort)
    assert m.index["labels"] == ["intercept", "p"]
    m = Q.measure(pop, "mean(p; over=sites, sites=sample(30), seed_key=2)", cohort)
    assert m.se_method == "analytic" and m.n_units == 30
    assert Q.measure(pop, "mean(p; over=sites, sites=sample(30), seed_key=2)", cohort).value == m.value
    assert Q.measure(pop, "mean(p; over=sites, sites=sample(30), seed_key=3)", cohort).value != m.value
    m = Q.measure(pop, "var(p; over=sites)", on={"generation": "each"})
    assert m.index["name"] == "generation" and len(m.value) == 4 and len(set(m.value)) == 1   # p is fixed


def test_on_generation_each_with_site_variables(pop):
    m = Q.measure(pop, "sum(2*p_now*(1 - p_now)*beta**2; over=sites, sites=causal, trait=y)",
                  on={"generation": "each"})
    assert len(m.value) == 4 and m.value[0] == pytest.approx(m.value[0])
    m = Q.measure(pop, "mean(G; by=site, sites=[1, 2])", on={"generation": "each"})
    assert m.index["name"] == ["generation", "site"] and len(m.value) == 8


# -- grammar, needs, errors --------------------------------------------------------------------

def test_site_requests_round_trip_through_the_grammar():
    for text in ("sum(2*p*q*beta**2; over=sites, sites=causal)",
                 "mean(x_std; by=site, sites=sample(50), seed_key=3)",
                 "mean(G; by=site, sites=[1, 5, 9])",
                 "D_matrix(; kind=gametic, sites=sample(20))",
                 "mean(A; pairs=full_siblings, sites=causal)"):
        d = Q.parse(text)
        assert Q.parse(Q.format(d)) == d, text
    assert Q.parse("mean(p; over=sites, sites=sample(5))")["sites"] == "sample(5)"
    assert Q.canonical("sum( beta_std ** 4 ; over=sites , sites=causal )") == \
        "sum(beta_std ** 4; over=sites, sites=causal)"
    with pytest.raises(ValueError, match="bad option value"):
        Q.parse("mean(p; over=sites, sites=sample(x))")


def test_needs_of_site_requests():
    assert Q.needs("sum(beta**2; over=sites, sites=causal)") == {"effects"}
    assert Q.needs("mean(x_std; by=site)") == {"genotypes"}
    assert Q.needs("cov(x_m, y; by=site)") == {"haplotypes", "values"}
    assert Q.needs("mean(A; pairs=full_siblings)") == {"genotypes", "pedigree"}
    assert Q.needs("mean_ld_score") == {"genotypes"}
    assert Q.needs("gamma") == {"haplotypes", "values"} or "gamma" in Q.VARIABLES


def test_errors(pop, cohort):
    with pytest.raises(ValueError, match="by=site"):
        Q.measure(pop, "mean(x_std)", cohort)
    with pytest.raises(ValueError, match="by=site"):
        Q.measure(pop, "mean(x_m[i]; pairs=mates)", cohort)
    with pytest.raises(ValueError, match="site variables only"):
        Q.measure(pop, "mean(x_std; over=sites)", cohort)
    with pytest.raises(ValueError, match="site variables only"):
        Q.measure(pop, "mean(g; over=sites)", cohort)
    with pytest.raises(ValueError, match="cannot be combined"):
        Q.measure(pop, "mean(p; over=sites, by=site)", cohort)
    with pytest.raises(ValueError, match="does not apply"):
        Q.measure(pop, "mean(p; over=sites, pairs=mates)", cohort)
    with pytest.raises(ValueError, match="unknown sites"):
        Q.measure(pop, "mean(p; over=sites, sites=nope)", cohort)
    with pytest.raises(IndexError):
        Q.measure(pop, "mean(p; over=sites, sites=[0, 99999])", cohort)
    with pytest.raises(ValueError, match="more sites"):
        Q.measure(pop, "mean(p; over=sites, sites=sample(99999))", cohort)
    with pytest.raises(ValueError, match="role"):
        Q.measure(pop, "mean(x_std[i]*x_std; pairs=mates, by=site)", cohort)
    with pytest.raises(ValueError, match="roles i and j"):
        Q.measure(pop, "mean(x_std[i]; by=site)", cohort)
    with pytest.raises(psg.core.errors.MissingDataError):
        Q.measure(pop.pedigree, "mean(p; over=sites)")


def test_dropped_genotypes_are_refused():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=10), psg.Noise(var=0.5))
    p = psg.Population(genome=psg.GenomeMap.uniform(40, n_chrom=2, morgans=2.0),
                       founders=psg.founders.Independent(n=60), traits=arch,
                       mating=psg.Mating(), seed=5, keep_genotypes=1, storage="dense").run(3)
    with pytest.raises(psg.core.errors.MissingDataError, match="no longer kept"):
        Q.measure(p, "mean(G; by=site)", p.cohort(generation=0))
    assert Q.measure(p, "mean(G; by=site)", p.cohort(generation=-1)).value is not None


def test_transmission_accessors_are_genotype_variables(pop, cohort):
    from popstatgensim.quantities.transmission import SITE_ACCESSORS

    ids = np.asarray(cohort.idx)
    sites = np.array([3, 20, 77])
    store = pop.genome
    for name in ("T_m", "T_p", "x_perp_m", "x_perp", "x_untr_p", "f_site"):
        m = Q.measure(pop, f"mean({name}; by=site, sites=[3, 20, 77], where=generation > 0)", cohort)
        want = np.asarray(SITE_ACCESSORS[name](store, ids, sites, 0), dtype=float).mean(0)
        np.testing.assert_allclose(m.value, want, atol=1e-12, err_msg=name)
    # Mendel's first law: the mean transmission indicator is one half
    m = Q.measure(pop, "mean(T_m; by=site, where=generation > 0)", cohort)
    assert abs(np.mean(m.value) - 0.5) < 0.02
    # the allele is the transmitted parental allele: x_m = T x_m[mother] + (1 - T) x_p[mother]
    m = Q.measure(pop, "mean(abs(x_m - T_m*x_m[mother] - (1 - T_m)*x_p[mother]); by=site, "
                       "sites=[3, 20, 77])", cohort)
    assert np.allclose(m.value, 0)
    assert Q.needs("mean(T_m; by=site)") == {"transmission"}


@pytest.mark.parametrize("request_text", [
    "var(x_p; by=site)",
    "cov(x_p, h_p; by=site)",
    "slope(x_u ~ (x_m[u] + x_p[u]); by=site)",
    "cov(x[i], x[j]; pairs=full_siblings, by=site)",
    "cov(x[i], x[j]; pairs=parent_offspring, members=anchored, by=site)",
])
def test_by_site_records_do_not_depend_on_where_n_units_is_counted(pop, request_text):
    """by_site_rows counts n_units once when there is no `where` (every site keeps every row);
    the records are byte-identical to those of the per-site count, which a `where` that keeps
    every row still takes."""
    on = {"generation": -1}
    plain = Q.measure(pop, request_text, on=on)
    kept = Q.measure(pop, request_text[:-1] + ", where=generation >= 0)", on=on)
    a, b = plain.to_dict(), kept.to_dict()
    for k in ("quantity", "id"):
        a.pop(k, None), b.pop(k, None)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_by_site_n_units_with_a_where_still_counts_per_site(pop, cohort):
    ids = np.asarray(cohort.idx)
    m = Q.measure(pop, "mean(G; by=site, sites=[3, 7, 9], where=G > 0)", cohort)
    G = pop.genome.haplotypes(ids).astype(float).sum(1)
    assert m.n_units == [int((G[:, k] > 0).sum()) for k in (3, 7, 9)]


def test_g_perp_uses_cached_g_add_and_falls_back_when_pinned(pop, cohort, monkeypatch):
    """PSGS-E12: `_var_g_perp` subtracts cached `g_add` without decoding causal haplotypes when
    additive components are unpinned, and falls back to `x_perp @ beta` when `pin=True`."""
    ids = np.asarray(cohort.idx)
    ref = Q.values(pop, "sum_sites(beta*x_perp)", ids)
    # Fail if haplotypes() is called on the unpinned population
    monkeypatch.setattr(pop.genome, "haplotypes", lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("g_perp should not decode haplotypes when g_add is cached")))
    gp = Q.values(pop, "g_perp", ids)
    np.testing.assert_allclose(gp, ref, atol=1e-12)
    # Pinned Additive component must fall back to x_perp @ beta (not subtract rescaled g_add)
    arch = psg.Architecture()
    arch.trait("p", psg.Additive(var=0.5, n_causal=20, pin=True), psg.Noise(var=0.5))
    pp = psg.Population(genome=psg.GenomeMap.uniform(60, n_chrom=2, morgans=2.0),
                        founders=psg.founders.Independent(n=80), traits=arch, seed=11).run(2)
    c = pp.cohort()
    np.testing.assert_allclose(Q.values(pp, "g_perp", c.idx),
                               Q.values(pp, "sum_sites(beta*x_perp)", c.idx), atol=1e-12)


def test_by_site_hoisted_jackknife_matches_per_site_unique(pop, cohort):
    """PSGS-E12: hoisted jackknife group codes in `by_site_rows` produce bit-identical values,
    SEs, and group counts both without `where` and with a `where` dropping partial/full groups."""
    from popstatgensim.quantities.context import QuantityContext
    from popstatgensim.quantities.statistics import compute

    sites = [0, 3, 7, 15, 22]
    ids = np.asarray(cohort.idx)
    groups = QuantityContext(pop, cohort).birth_group(ids)
    G = pop.genome.genotypes(ids, sites).astype(np.float64)
    for where_clause, mask_fn in [("", lambda col: np.ones(col.size, bool)),
                                  (", where=G > 0", lambda col: col > 0)]:
        m = Q.measure(pop, f"mean(G; by=site, sites={sites}, se=jackknife{where_clause})", cohort)
        for j in range(len(sites)):
            sel = mask_fn(G[:, j])
            val, se, _, n_grp = compute("mean", G[sel, j:j + 1], se_method="jackknife",
                                        groups=groups[sel])
            assert m.value[j] == pytest.approx(float(val[0]), rel=0, abs=1e-15)
            if np.isnan(se[0]):
                assert np.isnan(m.se[j])
            else:
                assert m.se[j] == pytest.approx(float(se[0]), rel=0, abs=1e-15)
            assert m.n_groups[j] == n_grp
