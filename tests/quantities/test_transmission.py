"""popstatgensim.quantities.transmission: T, x_perp, untransmitted alleles, Theta, f, N_e."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.core.errors import MissingDataError
from popstatgensim.quantities import transmission as tr


def _pop(seed=5, n=120, sites=150, generations=4, linked=True, offspring=None):
    kw = {"offspring": offspring} if offspring is not None else {}
    mating = psg.Mating(**kw) if kw else None
    genome = (psg.GenomeMap.uniform(sites, n_chrom=3, morgans=3.0) if linked
              else psg.GenomeMap.unlinked_sites(sites))
    args = dict(genome=genome, founders=psg.founders.Independent(n=n), seed=seed)
    if mating is not None:
        args["mating"] = mating
    return psg.Population(**args).run(generations)


@pytest.fixture(scope="module", params=["linked", "unlinked"])
def pop(request):
    return _pop(linked=request.param == "linked")


def _last(pop):
    return pop.cohort(-1).idx


def test_T_reproduces_offspring_haplotypes(pop):
    store, ids = pop.genome, _last(pop)
    T = tr.transmission_indicator(store, ids)
    own = store.haplotypes(ids)
    mo, fa = store.parents(ids)
    for u, par in enumerate((mo, fa)):
        h = store.haplotypes(par)
        want = np.where(T[:, u] == 1, h[:, 0], h[:, 1])
        assert np.array_equal(want, own[:, u])
    assert Q.measure(pop, "T_mismatch", pop.cohort(-1)).value == 0.0


def test_T_is_one_minus_strand_and_site_subsets_agree(pop):
    store = pop.genome
    ids = np.array([int(store.generation_slices[3].start) + k for k in (0, 3, 7)]
                   + [int(store.generation_slices[4].start) + 1])
    sites = np.array([0, 5, 77, 149])
    full = tr.transmission_indicator(store, ids)
    assert np.array_equal(tr.transmission_indicator(store, ids, sites), full[:, :, sites])
    for r, i in enumerate(ids):
        g = int(store.generation_of(np.array([i]))[0])
        rec = store.transmission(g)
        gam = 2 * (i - store.generation_slices[g].start) + np.arange(2)
        s = (rec.strand(store.map.n_sites) if store.map.unlinked
             else rec.strand(store.map.ticks))[gam]
        assert np.array_equal(full[r], 1 - s)


def test_founders_have_no_transmission(pop):
    with pytest.raises(ValueError, match="founders"):
        tr.transmission_indicator(pop.genome, np.array([0]))


def test_segregation_residual_and_untransmitted(pop):
    store, ids = pop.genome, _last(pop)
    T = tr.transmission_indicator(store, ids).astype(float)
    r = tr.segregation_residual(store, ids)
    mo, fa = store.parents(ids)
    for u, par in enumerate((mo, fa)):
        h = store.haplotypes(par).astype(float)
        assert np.allclose(r[:, u], (T[:, u] - 0.5) * (h[:, 0] - h[:, 1]))
        ref = store.untransmitted(ids, ("mother", "father")[u])
        assert np.array_equal(tr.untransmitted(store, ids)[:, u], ref)
    g = store.genotypes(ids).astype(float)
    assert np.allclose(r.sum(axis=1), g - 0.5 * store.genotypes(mo) - 0.5 * store.genotypes(fa))
    has_origin = getattr(store, "track_origin", True)
    for name in tr.SITE_ACCESSORS:
        if name == "f_site" and not has_origin:
            with pytest.raises(MissingDataError, match="track_origin"):
                tr.SITE_ACCESSORS[name](store, ids[:5], np.arange(10))
            continue
        assert tr.SITE_ACCESSORS[name](store, ids[:5], np.arange(10)).shape == (5, 10)


def test_transmission_summaries(pop):
    c = pop.cohort(-1)
    t = Q.measure(pop, "T_mean", c)
    assert t.index["labels"] == ["m", "p"] and np.allclose(t.value, 0.5, atol=0.03)
    v = Q.measure(pop, "x_perp_var", c)
    assert v.index["labels"] == ["m", "p", "total"]
    assert v.value[2] == pytest.approx(v.value[0] + v.value[1], rel=0.2)
    corr = Q.measure(pop, "x_perp_corr", c)
    assert np.all(np.abs(corr.value) < 0.05)
    u = Q.measure(pop, "x_untr_mean", c)
    assert np.allclose(u.value[:2], u.value[2:], atol=0.03)
    sub = Q.measure(pop, "T_mean(; n_sites=20)", c)
    assert sub.value[0] == pytest.approx(0.5, abs=0.1)


# -- IBD ---------------------------------------------------------------------------------------

def test_baseline_zero_matches_founder_origin_and_walk_agrees():
    pop = _pop(generations=3)
    store, ids = pop.genome, _last(pop)[:20]
    sites = np.arange(0, 150, 3)
    o0 = tr.allele_origin(store, ids, sites, 0)
    # force the walk to generation 0: the founders' own codes name the same partition
    walked = tr.allele_origin(store, ids, sites, 1)
    # alleles are IBD since generation 1 only if their generation-1 ancestors coincide;
    # IBD since generation 1 implies IBD since the founders
    for u in range(2):
        for v in range(2):
            w = walked[:, u][:, None, :] == walked[:, v][None, :, :]
            f = o0[:, u][:, None, :] == o0[:, v][None, :, :]
            assert not np.any(w & ~f)
    # one generation back: the baseline allele is a haplotype of a parent
    last = np.flatnonzero(store.generation_of(ids) == 3)
    one = tr.allele_origin(store, ids[last], sites, 2)
    mo, fa = store.parents(ids[last])
    assert set(np.unique(one[:, 0] // 2)) <= set(np.unique(mo))
    assert set(np.unique(one[:, 1] // 2)) <= set(np.unique(fa))


def test_baseline_is_own_allele_for_early_individuals():
    pop = _pop(generations=2)
    store = pop.genome
    ids = np.arange(5)
    o = tr.allele_origin(store, ids, None, 2)
    assert np.array_equal(o[:, 0, 0], 2 * ids) and np.array_equal(o[:, 1, 0], 2 * ids + 1)
    assert tr.f_site(store, ids, None, 2).sum() == 0


def test_full_sibling_kinship_is_a_quarter():
    pop = _pop(n=300, sites=400, generations=3, seed=11)
    m = Q.measure(pop, "mean(Theta; pairs=full_siblings)", pop.cohort(-1))
    assert m.value == pytest.approx(0.25 + 0.0, abs=max(4 * m.se, 0.02))
    # the parent-offspring kinship is 1/4 as well, and the four side pairs average to Theta
    po = Q.measure(pop, "mean(Theta; pairs=parent_offspring)", pop.cohort(generations=[-2, -1]))
    assert po.value == pytest.approx(0.25, abs=0.03)


def test_theta_is_the_site_average_and_differs_from_cm_weighted():
    pop = _pop(n=200, sites=300, generations=3, seed=2)
    store = pop.genome
    ids = _last(pop)[:40]
    a, b = ids[:20], ids[20:]
    th = tr.theta_site_average(store, a, b)
    uv = tr.theta_uv(store, a, b)
    assert uv.shape == (20, 2, 2, 300)
    assert np.allclose(th.reshape(20, 2, 2), uv.mean(axis=3))
    # on a uniform map the two weightings agree up to the site spacing
    cm = store.ibd_sharing(a, b).kinship
    assert np.allclose(th.mean(axis=1), cm, atol=0.05)
    # the algebra variables are the same numbers
    pair = np.column_stack([a, b])
    from popstatgensim.quantities.context import QuantityContext
    ctx = QuantityContext(pop, ids)
    assert np.allclose(Q.VARIABLES["Theta"].fn(ctx, a, b, None, {}), th.mean(axis=1))
    assert np.allclose(Q.VARIABLES["pi"].fn(ctx, a, b, None, {}), 2 * th.mean(axis=1))
    assert np.allclose(Q.VARIABLES["Theta_mp"].fn(ctx, a, b, None, {}), th[:, 1])
    del pair


def test_self_kinship_and_realized_f():
    pop = _pop(n=60, sites=200, generations=5, seed=3)
    store = pop.genome
    ids = _last(pop)
    f = tr.realized_f(store, ids)
    th = tr.theta_site_average(store, ids, ids)
    assert np.allclose(th.mean(axis=1), (1 + f) / 2)
    assert np.allclose(Q.values(pop, "f", ids), f)
    assert f.mean() > 0                         # small population: some inbreeding appears
    assert tr.f_site(store, ids, np.arange(7)).shape == (ids.size, 7)
    # a pedigree expectation of the same quantity: realized f tracks f_hat (relative to founders)
    m = Q.measure(pop, "mean(f - f_hat)", pop.cohort(-1))
    assert abs(m.value) < 0.03


def test_baseline_on_pair_variable_matches_pedigree_expectation():
    pop = _pop(n=300, sites=300, generations=4, seed=7)
    c = pop.cohort(-1)
    m = Q.measure(pop, "mean(Theta - Theta_hat; pairs=full_siblings, base_generation=2)", c)
    assert abs(m.value) < max(4 * m.se, 0.03)


def test_N_e_under_random_mating_is_close_to_census():
    pop = _pop(n=200, sites=500, generations=4, seed=13,
               offspring=psg.Offspring.poisson())
    c = pop.cohort(-1)
    est = Q.measure(pop, "N_e(; n_pairs=4000, n_sites=500)", c)
    census = pop.genome.generation_slices[2].stop - pop.genome.generation_slices[2].start
    assert est.value == pytest.approx(census, rel=0.2)
    assert est.se > 0 and est.se_method == "analytic"
    # a deeper baseline accumulates coalescence: P grows, N_e falls
    deep = Q.measure(pop, "N_e(; n_pairs=4000, n_sites=500, baseline=1)", c)
    assert deep.value < est.value
    # one value per generation
    each = Q.evaluate(pop, None, [{"id": "ne", "quantity": "N_e(; n_pairs=2000, n_sites=300)",
                                   "on": {"generation": [2, 3]}}])[0]
    assert len(each.value) == 2


def test_ibd_member_rows_is_the_all_pairs_mean():
    """r_i from label counts equals the brute-force mean of Theta over i's pairs, at several
    baselines, so P = mean(r) is the all-pairs IBD probability."""
    pop = _pop(n=30, sites=60, generations=4, seed=3)
    store = pop.genome
    for g, base in ((4, 3), (4, 0), (3, 1)):
        ids = pop.cohort(g).idx
        n = ids.size
        r = tr.ibd_member_rows(store, ids, None, base)
        a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        off = a != b
        th = tr.theta_site_average(store, ids[a[off]], ids[b[off]], None, base).mean(axis=1)
        want = np.bincount(a[off], weights=th, minlength=n) / (n - 1)
        np.testing.assert_allclose(r, want, rtol=0, atol=1e-15)
        assert r.mean() == pytest.approx(th.mean(), abs=1e-15)


def test_N_e_counts_all_pairs():
    """With two offspring per monogamous pair, the only pairs IBD since the parents' generation
    are full siblings (one per member, kinship about 1/4): P = 1/(4 (n - 1)), N_e about 2 (n - 1)
    (twice the census size), now without the noise of sampled pairs. The all-pairs default
    matches the brute force; ``n_pairs=`` still samples."""
    pop = _pop(n=400, sites=400, generations=3, seed=11,
               offspring=psg.Offspring.equal())
    c = pop.cohort(-1)
    n = c.idx.size
    est = Q.measure(pop, "N_e(; n_sites=400)", c)
    assert est.value == pytest.approx(2 * (n - 1), rel=0.05)
    assert 0 < est.se < 0.05 * est.value and est.n_units == n
    r = tr.ibd_member_rows(pop.genome, c.idx, None, 2)
    assert est.value == pytest.approx(1 / (2 * r.mean()), rel=1e-12)
    # the writeup's N_e (IBD since the founders) of the parents' generation is the expected
    # inbreeding of the offspring: deeper than one generation, so smaller
    parents = Q.measure(pop, "N_e(; n_sites=400, baseline=0)", pop.cohort(-2))
    assert parents.value < est.value
    sampled = Q.measure(pop, "N_e(; n_pairs=3000, n_sites=400)", c)
    assert sampled.n_units == 3000


def test_N_e_errors():
    pop = _pop(n=40, sites=50, generations=2)
    with pytest.raises(ValueError, match="one generation"):
        Q.measure(pop, "N_e", pop.cohort(generations=[-2, -1]))
    with pytest.raises(ValueError, match="earlier generation"):
        Q.measure(pop, "N_e", pop.cohort(0))


def test_needs_and_registration():
    for name in ("T_mean", "T_mismatch", "x_perp_var", "x_perp_corr", "x_untr_mean", "N_e"):
        assert name in Q.FUNCTIONS
    for name in ("Theta", "pi", "Theta_mm", "Theta_mp", "Theta_pm", "Theta_pp"):
        assert name in Q.variable_names("pair")
    assert "f" in Q.variable_names("individual")
    assert Q.needs("mean(Theta; pairs=full_siblings)") == {"origin", "pedigree"}
    with pytest.raises(Exception):
        Q.measure(pop_pedigree(), "mean(Theta; pairs=full_siblings)")


def pop_pedigree():
    return _pop(n=20, sites=10, generations=2).pedigree


def test_identical_twins_at_the_baseline_share_their_alleles():
    """Audit batch 5, #16: with ``baseline > 0`` the haplotypes that stop at an identical twin of
    the baseline generation take the code of the genome it carries (`mz_alias`), so an MZ pair
    in the baseline generation has realized Theta = 1/2 (not 0), as with baseline 0, and their
    children are related like full sibs' children."""
    pop = psg.Population(genome=psg.GenomeMap.uniform(150, n_chrom=3, morgans=3.0),
                         founders=psg.founders.Independent(n=120),
                         mating=psg.Mating(twins=psg.mating.Twins(mz=0.4, dz=0.0)),
                         seed=3).run(3)
    ped, store = pop.pedigree, pop.genome
    assert ped.mz_alias is not None
    co, mz, gen = ped.co_twin, ped.twin_mz, np.asarray(ped.generation)
    first = np.flatnonzero((co >= 0) & (mz == 1) & (np.arange(ped.n) < co) & (gen == 1))
    assert first.size
    a, b = first, co[first]
    th0 = tr.theta_site_average(store, a, b, None, 0).mean(axis=1)
    np.testing.assert_allclose(th0, 0.5)
    th1 = tr.theta_site_average(store, a, b, None, 1, ped.mz_alias).mean(axis=1)
    np.testing.assert_allclose(th1, 0.5)
    # without the alias the baseline codes split the one genome in two
    assert np.all(tr.theta_site_average(store, a, b, None, 1).mean(axis=1) == 0.0)
    # the quantity API passes the alias itself: at the baseline, realized and pedigree kinship
    # of full sibs (MZ pairs among them) agree exactly
    m = Q.measure(pop, "mean(Theta - Theta_hat; pairs=full_siblings, base_generation=1)",
                  pop.cohort(1))
    assert m.value == pytest.approx(0.0, abs=1e-12)
    o = tr.allele_origin(store, b, None, 1, ped.mz_alias)
    np.testing.assert_array_equal(o, tr.allele_origin(store, a, None, 1, ped.mz_alias))
