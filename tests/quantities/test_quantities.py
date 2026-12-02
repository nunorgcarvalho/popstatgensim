"""popstatgensim.quantities: grammar, variables, index sets, statistics, uncertainty, records."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.checks.core.records import Measurement, from_json, to_json
from popstatgensim.core.errors import MissingDataError
from popstatgensim.population.relations import enumerate_relation
from popstatgensim.quantities.statistics import compute


def _pop(seed=3, n=500, sites=300, generations=3, q=(1.0, 0.5)):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=100), psg.ParentalGenetic(var=0.05),
               psg.Group(by="sibship", var=0.1), psg.Noise(var=0.4))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.5), partners=psg.Partners(q=list(q)),
                        offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.uniform(sites, n_chrom=4, morgans=4.0),
                          founders=psg.founders.Independent(n=n), traits=arch, mating=mating,
                          seed=seed).run(generations)


@pytest.fixture(scope="module")
def pop():
    return _pop()


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort(generations=[-2, -1])


def val(pop, comp, ids):
    return pop.values.get("y", comp, individuals=ids)


def g_of(pop, ids):
    return val(pop, "additive", ids)


def e_of(pop, ids):
    return val(pop, None, ids) - g_of(pop, ids)


# -- grammar -----------------------------------------------------------------------------------

EXAMPLES = [
    ("corr(y[i], y[j]; pairs=mates)", {"stat": "corr", "args": ["y[i]", "y[j]"], "pairs": "mates"}),
    ("var(g-0.5*g[mother]-0.5*g[father])",
     {"stat": "var", "args": ["g - 0.5 * g[mother] - 0.5 * g[father]"]}),
    ("slope(g[j] ~ g[i] + e[i]; pairs=parent_offspring)",
     {"stat": "slope", "args": ["g[j]", "g[i]", "e[i]"], "pairs": "parent_offspring"}),
    ("cov(g[i], e[j]; by=generation[j], pairs=nuclear_family+unrelated, symmetrize=false)",
     {"stat": "cov", "args": ["g[i]", "e[j]"], "pairs": "nuclear_family+unrelated",
      "symmetrize": False, "by": "generation[j]"}),
    ("mean(Theta_hat; pairs=path(4,2,[[1,2]]))",
     {"stat": "mean", "args": ["Theta_hat"], "pairs": "path(4, 2, [[1, 2]], sink, sink)"}),
    ("M_e(; trait=y)", {"stat": "M_e", "args": [], "trait": "y"}),
    ("N_e", {"stat": "N_e", "args": []}),
    ("quantile(edu.y; p=0.9)", {"stat": "quantile", "args": ["edu.y"], "p": 0.9}),
    ("fraction(y > 1 and not g < 0; where=sex == 0)",
     {"stat": "fraction", "args": ["y > 1 and (not g < 0)"], "where": "sex == 0"}),
]


@pytest.mark.parametrize("text,want", EXAMPLES)
def test_parse_format_round_trip(text, want):
    d = Q.parse(text)
    assert d == want
    assert Q.parse(Q.format(d)) == d
    assert Q.format(Q.format(d)) == Q.format(d)
    assert Q.canonical(text) == Q.format(d) and Q.canonical(d) == d


def test_canonical_text_ignores_spacing():
    assert Q.canonical("var( g )") == Q.canonical("var(g)") == "var(g)"
    assert Q.canonical("corr(y[i],y[j];pairs=Mates)") == "corr(y[i], y[j]; pairs=mates)"
    assert Q.canonical("slope(y ~ (a + b) + c)") == "slope(y ~ (a + b) + c)"


@pytest.mark.parametrize("bad", [
    "corr(y[k], y[j])", "var(__import__('os').system('x'))", "var(y; foo=1)", "var(y.real.x)",
    "mean(y; pairs=mates+1)", "var(lambda: 1)", "var(y)(1)", "var(y; ; )", "cov(y ~ x)",
    "slope(y)", "var(y; symmetrize=maybe)", "var(open('f'))", "var(y[0])", "var('a')",
])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        Q.parse(bad)


# -- individual statistics ---------------------------------------------------------------------

def test_individual_statistics_match_numpy(pop, cohort):
    ids = cohort.idx
    g, y, e = g_of(pop, ids), val(pop, None, ids), e_of(pop, ids)
    n = ids.size
    want = {"var(g)": np.var(g), "mean(y)": y.mean(), "sd(e)": np.std(e),
            "cov(g, e)": np.cov(g, e, ddof=0)[0, 1], "corr(g, e)": np.corrcoef(g, e)[0, 1],
            "sum(y)": y.sum(), "count()": n, "count(y > 0)": (y > 0).sum(),
            "fraction(y > 0)": (y > 0).mean(), "quantile(y; p=0.25)": np.quantile(y, 0.25),
            "var(y - g - e)": 0.0, "mean(log(abs(y)))": np.log(np.abs(y)).mean(),
            "mean(y; where=sex == 1)": y[np.asarray(pop.individuals.sex)[ids] == 1].mean()}
    ms = Q.evaluate(pop, cohort, list(want))
    for m, (text, w) in zip(ms, want.items()):
        assert m.value == pytest.approx(w, rel=1e-10, abs=1e-12), text
    assert ms[0].se_method == "analytic" and ms[0].n_units == n and ms[0].index is None
    assert ms[0].id == "var(g)" and ms[0].quantity == {"stat": "var", "args": ["g"]}
    assert ms[6].se == 0.0 and ms[6].se_method == "exact"


def test_analytic_standard_errors(pop, cohort):
    g = g_of(pop, cohort.idx)
    n, gc = g.size, g - g.mean()
    v = np.var(g)
    m = Q.measure(pop, "var(g)", cohort)
    assert m.se == pytest.approx(math.sqrt((np.mean(gc ** 4) - v * v) / n), rel=1e-10)
    m = Q.measure(pop, "mean(g)", cohort)
    assert m.se == pytest.approx(math.sqrt(v / n), rel=1e-10)
    r = np.corrcoef(g, e_of(pop, cohort.idx))[0, 1]
    assert Q.measure(pop, "corr(g, e)", cohort).se == pytest.approx((1 - r * r) / math.sqrt(n))


def test_slope_matches_least_squares(pop, cohort):
    ids = cohort.idx
    y, g, e = val(pop, None, ids), g_of(pop, ids), e_of(pop, ids)
    m = Q.measure(pop, "slope(y ~ g + e)", cohort)
    X = np.column_stack([np.ones(ids.size), g, e])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(m.value, beta, atol=1e-10)                 # y = g + e exactly
    assert m.index == {"name": "coefficient", "labels": ["intercept", "g", "e"]}
    m = Q.measure(pop, "slope(y ~ g)", cohort)
    X = np.column_stack([np.ones(ids.size), g])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    XtXi = np.linalg.inv(X.T @ X)
    r = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Xw = X * (r / (1 - h))[:, None]
    se = np.sqrt(np.diag(XtXi @ Xw.T @ Xw @ XtXi))                       # HC3 sandwich
    np.testing.assert_allclose(m.value, beta, rtol=1e-9)
    np.testing.assert_allclose(m.se, se, rtol=1e-9)


def test_parent_roles_drop_founders_and_give_segregation_variance(pop):
    ids = np.arange(pop.individuals.n)                                 # every generation, founders included
    m = Q.measure(pop, "var(g - 0.5*g[mother] - 0.5*g[father])", ids)
    off = ids[pop.individuals.generation[ids] > 0]
    g = g_of(pop, np.arange(pop.individuals.n))
    mo, fa = pop.individuals.mother[off], pop.individuals.father[off]
    assert m.n_units == off.size
    assert m.value == pytest.approx(np.var(g[off] - 0.5 * (g[mo] + g[fa])), rel=1e-12)
    assert Q.measure(pop, "mean(y[mother])", pop.cohort(0)).n_units == 0


def test_by_gives_one_value_per_group(pop, cohort):
    m = Q.measure(pop, "var(g; by=generation)", cohort)
    assert m.index == {"name": "generation", "labels": cohort.generations}
    for g, v in zip(cohort.generations, m.value):
        assert v == pytest.approx(np.var(g_of(pop, pop.cohort(g).idx)), rel=1e-12)


def test_on_generation(pop):
    ms = Q.evaluate(pop, None, [{"id": "va", "quantity": "var(g)", "on": {"generation": "each"}},
                                {"id": "last", "quantity": "var(g)", "on": {"generation": -1}},
                                {"id": "two", "quantity": "var(g; by=sex)",
                                 "on": {"generation": [1, 2], "cohort": "census"}}])
    va, last, two = ms
    assert va.index == {"name": "generation", "labels": list(range(pop.n_generations))}
    for g, v in enumerate(va.value):
        assert v == pytest.approx(np.var(g_of(pop, pop.cohort(g).idx)), rel=1e-12)
    assert last.index is None and last.value == pytest.approx(va.value[-1], rel=1e-15)
    assert two.index["name"] == ["generation", "sex"] and two.index["labels"][0] == [1, 0]
    assert two.on == {"generation": [1, 2], "cohort": "census"}


def test_measurement_dicts_merge_args_and_round_trip_json(pop, cohort):
    m = Q.evaluate(pop, cohort, [{"id": "rho", "quantity": "corr(y[i], y[j]; pairs=mates)",
                                  "args": {"trait": "y"}, "on": {"cohort": "c"}}])[0]
    assert m.quantity == {"stat": "corr", "args": ["y[i]", "y[j]"], "pairs": "mates", "trait": "y"}
    back = from_json(to_json(m))
    assert isinstance(back, Measurement) and back.to_dict() == m.to_dict()
    json.loads(to_json(Q.measure(pop, "corr(g[i], e[j]; pairs=nuclear_family)", cohort)))
    with pytest.raises(ValueError, match="both"):
        Q.evaluate(pop, cohort, [{"quantity": "var(g; trait=y)", "args": {"trait": "y"}}])


# -- pair statistics ---------------------------------------------------------------------------

def _double(v1, v2, pairs):
    a, b = pairs[:, 0], pairs[:, 1]
    return np.concatenate([v1[a], v1[b]]), np.concatenate([v2[b], v2[a]])


def test_cross_value_pair_statistics_in_both_orders(pop, cohort):
    """Corr(g_i, e_j) and Corr(e_i, g_j): equal under double entry for a symmetric relation,
    different (each the direct computation) for an ordered one or without double entry."""
    ped, n = pop.pedigree, pop.individuals.n
    g, e = g_of(pop, np.arange(n)), e_of(pop, np.arange(n))
    for rel in ("full_siblings", "mates"):
        pairs = enumerate_relation(ped, rel, cohort.idx)
        ge, eg = (Q.measure(pop, f"corr({x}; pairs={rel})", cohort).value
                  for x in ("g[i], e[j]", "e[i], g[j]"))
        assert ge == pytest.approx(np.corrcoef(*_double(g, e, pairs))[0, 1], rel=1e-12)
        assert eg == pytest.approx(ge, rel=1e-12)
        a, b = pairs[:, 0], pairs[:, 1]
        listed = (Q.measure(pop, f"corr({x}; pairs={rel}, symmetrize=false)", cohort).value
                  for x in ("g[i], e[j]", "e[i], g[j]"))
        assert next(listed) == pytest.approx(np.corrcoef(g[a], e[b])[0, 1], rel=1e-12)
        assert next(listed) == pytest.approx(np.corrcoef(e[a], g[b])[0, 1], rel=1e-12)
    po = enumerate_relation(ped, "parent_offspring", cohort.idx)
    a, b = po[:, 0], po[:, 1]
    m1 = Q.measure(pop, "cov(g[i], e[j]; pairs=parent_offspring, members=both)", cohort)
    m2 = Q.measure(pop, "cov(e[i], g[j]; pairs=parent_offspring, members=both)", cohort)
    assert m1.value == pytest.approx(np.cov(g[a], e[b], ddof=0)[0, 1], rel=1e-12)    # parent g
    assert m2.value == pytest.approx(np.cov(e[a], g[b], ddof=0)[0, 1], rel=1e-12)    # child g
    assert m1.value != pytest.approx(m2.value)              # parental genetic effects: e_o ~ g_p
    assert m1.n_units == po.shape[0] and m1.se_method == "jackknife"


def test_jackknife_is_delete_one_family(pop, cohort):
    """The vectorized jackknife equals an explicit loop deleting one family at a time."""
    ped, n = pop.pedigree, pop.individuals.n
    g = g_of(pop, np.arange(n))
    pairs = enumerate_relation(ped, "full_siblings", cohort.idx)
    m = Q.measure(pop, "corr(g[i], g[j]; pairs=full_siblings)", cohort)
    fam = ped.couple_key(pairs[:, 1])
    fams = np.unique(fam)
    theta = []
    for f in fams:
        x, y = _double(g, g, pairs[fam != f])
        theta.append(np.corrcoef(x, y)[0, 1])
    theta = np.array(theta)
    se = math.sqrt((fams.size - 1) / fams.size * np.sum((theta - theta.mean()) ** 2))
    assert m.se == pytest.approx(se, rel=1e-8) and m.n_groups == fams.size
    # the same through compute() for every moment statistic
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(60, 3))
    groups = rng.integers(0, 12, size=60)
    for stat, cols in (("mean", [0]), ("var", [0]), ("sd", [0]), ("cov", [0, 1]),
                       ("corr", [0, 1]), ("sum", [0]), ("slope", [0, 1, 2])):
        vals, se, how, G = compute(stat, Z[:, cols], se_method="jackknife", groups=groups)
        loo = np.array([compute(stat, Z[groups != k][:, cols], se_method="none")[0]
                        for k in np.unique(groups)])
        want = np.sqrt((G - 1) / G * ((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
        np.testing.assert_allclose(se, want, rtol=1e-8, err_msg=stat)
        assert how == "jackknife" and G == 12


def test_relation_sets_give_one_value_per_relation(pop, cohort):
    m = Q.measure(pop, "corr(g[i], g[j]; pairs=nuclear_family+unrelated+full_siblings, members=both)", cohort)
    assert m.index == {"name": "relation",
                       "labels": ["mates", "parent_offspring", "full_siblings", "unrelated"]}
    for rel, v, k in zip(m.index["labels"][:3], m.value, m.n_units):
        assert v == pytest.approx(Q.measure(pop, f"corr(g[i], g[j]; pairs={rel}, members=both)", cohort).value,
                                  rel=1e-15)
        assert k == enumerate_relation(pop.pedigree, rel, cohort.idx).shape[0]
    assert abs(m.value[3]) < 0.15 and m.value[0] > 0.1                # unrelated vs mates
    m = Q.measure(pop, "count(; pairs=close_family)", cohort)
    assert len(m.value) == 7 and m.se_method == "exact"


def test_counts_and_sums_take_each_pair_once(pop, cohort):
    k = enumerate_relation(pop.pedigree, "full_siblings", cohort.idx).shape[0]
    assert Q.measure(pop, "count(; pairs=full_siblings)", cohort).value == k
    assert Q.measure(pop, "count(; pairs=full_siblings, symmetrize=false)", cohort).value == k
    s = Q.measure(pop, "sum(Theta_hat; pairs=full_siblings)", cohort).value
    assert s == pytest.approx(Q.measure(pop, "mean(Theta_hat; pairs=full_siblings)", cohort).value * k)


def test_mates_by_round_and_members_parents(pop):
    parents, kids = pop.cohort(-2), pop.cohort(-1)
    u = pop.unions
    rows = np.flatnonzero(np.asarray(u.generation) == pop.generation)
    y = val(pop, None, np.arange(pop.individuals.n))
    mo, fa, rnd = (np.asarray(c)[rows] for c in (u.mother, u.father, u.round))
    m = Q.measure(pop, "corr(y[i], y[j]; pairs=mates, symmetrize=false, by=round)", parents)
    assert m.index == {"name": "round", "labels": sorted(set(rnd.tolist()))}
    for r, v in zip(m.index["labels"], m.value):
        assert v == pytest.approx(np.corrcoef(y[mo[rnd == r]], y[fa[rnd == r]])[0, 1], rel=1e-12)
    # members=parents: the matings that produced the cohort (childless ones excluded)
    used = np.unique(np.asarray(pop.individuals.union)[kids.idx])
    m = Q.measure(pop, "count(; pairs=mates, members=parents)", kids)
    assert m.value == used.size
    # members=anchored: j in the cohort, i anywhere
    po = Q.measure(pop, "count(; pairs=parent_offspring, members=anchored)", kids)
    assert po.value == 2 * kids.n


def test_pair_variables_and_exact_pedigree_mode(pop, cohort):
    m = Q.measure(pop, "mean(Theta_hat; pairs=full_siblings)", cohort)
    pairs = enumerate_relation(pop.pedigree, "full_siblings", cohort.idx)
    assert m.value == pytest.approx(pop.pedigree.kinship(pairs[:, 0], pairs[:, 1]).mean())
    assert m.se == 0 and m.se_method == "exact"
    # a bare pedigree: hats work, values do not
    ped = pop.pedigree
    m2 = Q.measure(ped, "mean(Theta_hat; pairs=full_siblings)", cohort.idx)
    assert m2.value == pytest.approx(m.value, rel=1e-15)
    assert Q.measure(ped, "mean(pi_hat - 2*Theta_hat; pairs=first_cousins)", cohort.idx).value == 0
    q = Q.measure(ped, "mean(Theta_hat; pairs=path(4, 2, [[1, 2]]))", cohort.idx)
    assert q.value == pytest.approx(1 / 16, abs=0.01)
    with pytest.raises(MissingDataError):
        Q.measure(ped, "var(g)", cohort.idx)
    assert Q.measure(ped, "mean(f_hat)", None).se_method == "exact"
    # sampled relations are never exact
    assert Q.measure(pop, "mean(Theta_hat; pairs=unrelated, depth=2)", cohort).se_method == "jackknife"


def test_sampled_pairs_are_reproducible_and_keyed(pop, cohort):
    a = Q.measure(pop, "corr(y[i], y[j]; pairs=random, n_pairs=300)", cohort)
    b = Q.measure(pop, "corr(y[i], y[j]; pairs=random, n_pairs=300)", cohort)
    c = Q.measure(pop, "corr(y[i], y[j]; pairs=random, n_pairs=300, seed_key=1)", cohort)
    assert a.value == b.value and a.value != c.value and a.n_units == 300


def test_errors(pop, cohort):
    with pytest.raises(ValueError, match="role"):
        Q.measure(pop, "corr(y, y; pairs=mates)", cohort)
    with pytest.raises(ValueError, match="pairs"):
        Q.measure(pop, "mean(y[i])", cohort)
    with pytest.raises(ValueError, match="pair variable"):
        Q.measure(pop, "mean(Theta_hat)", cohort)
    with pytest.raises(ValueError, match="unknown variable"):
        Q.measure(pop, "var(nope)", cohort)
    with pytest.raises(ValueError, match="takes 2"):
        Q.measure(pop, "corr(y)", cohort)
    with pytest.raises(ValueError, match="unknown statistic"):
        Q.measure(pop, "nope(y)", cohort)
    with pytest.raises(ValueError, match="mate pairs"):
        Q.measure(pop, "mean(round; pairs=full_siblings)", cohort)
    with pytest.raises(ValueError, match="site variables only"):
        Q.measure(pop, "mean(y; over=sites)", cohort)
    with pytest.raises(KeyError):
        Q.measure(pop, "var(g; trait=nope)", cohort)


# -- variables, registry, needs ----------------------------------------------------------------

def test_g_holds_dominance_and_gene_by_gene_interaction_and_g_add_the_additive_part():
    """D-0038: g is the value of the own genotype in any form; the parental effect is in e."""
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.3, n_causal=60, name="A1"), psg.Additive(var=0.1, n_causal=60, name="A2"),
               psg.Dominance(var=0.1, n_causal=60), psg.ParentalGenetic(var=0.05),
               psg.Interaction(a="y.A1", b="y.A2", coef=0.2, name="GG"), psg.Noise(var=0.4))
    p = psg.Population(genome=psg.GenomeMap.uniform(300, n_chrom=4, morgans=4.0),
                       founders=psg.founders.Independent(n=300), traits=arch, seed=5).run(3)
    ids = p.cohort(generations=[-1]).idx
    v = lambda c: p.values.get("y", c, individuals=ids)
    np.testing.assert_allclose(Q.values(p, "g_add", ids), v("A1") + v("A2"), atol=1e-12)
    np.testing.assert_allclose(Q.values(p, "g", ids),
                               v("A1") + v("A2") + v("dominance") + v("GG"), atol=1e-12)
    np.testing.assert_allclose(Q.values(p, "g + e", ids), v(None), atol=1e-12)
    np.testing.assert_allclose(Q.values(p, "e", ids), v("parental_genetic") + v("noise"), atol=1e-12)


def test_e_is_latent_minus_g_and_components_resolve(pop, cohort):
    ids = cohort.idx
    np.testing.assert_allclose(Q.values(pop, "e", ids), e_of(pop, ids))
    np.testing.assert_allclose(Q.values(pop, "g + e", ids), val(pop, None, ids), atol=1e-12)
    np.testing.assert_allclose(Q.values(pop, "parental_genetic + group_sibship + noise", ids), e_of(pop, ids),
                               atol=1e-12)
    np.testing.assert_allclose(Q.values(pop, "y.additive", ids), g_of(pop, ids))
    np.testing.assert_allclose(Q.values(pop, "n_offspring", ids),
                               pop.individuals.offspring_counts()[ids])
    with pytest.raises(ValueError, match="mother"):
        Q.values(pop, "g[mother]", pop.cohort(0).idx)


def test_truth_and_quantities_agree(pop, cohort):
    t = cohort.truth("y")
    assert Q.measure(pop, "var(e)", cohort).value == pytest.approx(t.var["y.e"], rel=1e-10)
    assert Q.measure(pop, "var(g)", cohort).value == pytest.approx(t.var_A["y"], rel=1e-10)


def test_registered_functions_and_needs(pop, cohort):
    assert Q.measure(pop, "M_e", cohort).se_method == "exact"
    assert "M_e" in Q.FUNCTIONS and "g" in Q.VARIABLES and "Theta_hat" in Q.variable_names("pair")
    assert Q.needs("var(g)") == {"values"}
    assert Q.needs("mean(Theta_hat; pairs=mates)") == {"pedigree"}
    assert Q.needs("var(g[mother])") == {"values", "pedigree"}
    assert Q.needs("sum(beta**2 * D_nongametic; over=sites, sites=causal)") == {"haplotypes", "effects"}


def test_cohort_quantity_forward(pop, cohort):
    assert cohort.quantity("var(g)").value == Q.measure(pop, "var(g)", cohort).value
