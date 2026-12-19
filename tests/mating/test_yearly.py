"""The yearly mating model: matching law, affinity, relatedness, mechanism, Population wiring."""

from __future__ import annotations

import numpy as np
import pytest
from numba import njit

import popstatgensim as psg
from popstatgensim.mating import Mating, YearlyMating
from popstatgensim.mating.model import as_mating
from popstatgensim.mating.yearly import (Affinity, Candidates, MateChooser, PairWeights,
                                         ancestor_table, eta_from_rate, rate_from_eta,
                                         sample_matching)
from popstatgensim.population.mate_history import MatePairHistory

EXACT = Candidates(exact_below=10 ** 9)
CAND = Candidates(exact_below=0, k=16)


def _pop(mating, n=600, generations=2, seed=1, **kw):
    return psg.Population(genome=psg.GenomeMap.uniform(200), founders=psg.founders.Independent(n=n),
                          mating=mating, seed=seed, **kw).run(generations)


# -- matching law -------------------------------------------------------------------------------

def test_rate_conversions_invert():
    m = np.array([0.05, 0.3, 0.8])
    np.testing.assert_allclose(rate_from_eta(eta_from_rate(m)), m, rtol=1e-9)


@pytest.mark.parametrize("cand", [EXACT, CAND], ids=["exact", "candidates"])
def test_matching_is_one_to_one_and_hits_the_rate(cand):
    rng = np.random.default_rng(0)
    n = 1500
    e = np.full(n, eta_from_rate(0.3))
    rates = []
    for _ in range(3):
        mf, info = sample_matching(e, e, rng=rng, candidates=cand)
        got = mf[mf >= 0]
        assert np.unique(got).size == got.size
        rates.append((mf >= 0).mean())
    assert info["sampler"] == ("exact" if cand is EXACT else "candidates")
    assert abs(np.mean(rates) - 0.3) < 0.025


def test_neutral_individual_term_gives_the_mate_correlation():
    rng = np.random.default_rng(1)
    n, beta = 1500, 1.0
    rho = (np.sqrt(5) - 1) / 2
    g = beta * rho
    cs, lo, hi = [], [], []
    for _ in range(3):
        zf, zm = rng.normal(size=n), rng.normal(size=n)
        e = np.full(n, eta_from_rate(0.3))
        mf, _ = sample_matching(e, e, zf[:, None], zm[:, None], np.array([[beta]]), g / 2 * zf ** 2,
                                g / 2 * zm ** 2, rng=rng, sweeps=6, candidates=EXACT, scale=True)
        ok = mf >= 0
        cs.append(np.corrcoef(zf[ok], zm[mf[ok]])[0, 1])
        lo.append(ok[np.abs(zf) < 0.5].mean())
        hi.append(ok[np.abs(zf) > 1.5].mean())
    assert abs(np.mean(cs) - rho) < 0.04
    assert abs(np.mean(hi) - np.mean(lo)) < 0.06          # mating success flat in z
    assert abs(np.mean(lo) - 0.3) < 0.04                   # the scale keeps the rate


def test_grid_candidates_follow_a_location_kernel():
    rng = np.random.default_rng(2)
    n, ell = 4000, 0.05
    Xf, Xm = rng.random((n, 2)), rng.random((n, 2))
    aff = Affinity.kernel(("x", "y"), ell)
    B, G, _ = aff.matrices()
    e = np.full(n, eta_from_rate(0.3))
    qf = 0.5 * np.einsum("na,ab,nb->n", Xf, G, Xf)
    qm = 0.5 * np.einsum("na,ab,nb->n", Xm, G, Xm)
    res = {}
    for name, cand in (("exact", EXACT), ("grid", Candidates(exact_below=0))):
        mf, info = sample_matching(e, e, Xf, Xm, B, qf, qm, rng=rng, candidates=cand,
                                   names=aff.variables, widths=aff.widths())
        ok = mf >= 0
        res[name] = (ok.mean(), np.linalg.norm(Xf[ok] - Xm[mf[ok]], axis=1).mean())
        if name == "grid":
            assert info["grid"] == ["x", "y"]
    assert abs(res["grid"][0] - res["exact"][0]) < 0.03
    assert abs(res["grid"][1] - res["exact"][1]) < 0.01
    assert res["exact"][1] < 0.1                            # random pairs are ~0.52 apart


# -- affinity -----------------------------------------------------------------------------------

def test_affinity_constructors():
    a = Affinity.correlation({"edu": 0.4, "age": 0.9})
    B, Gf, Gm = a.matrices()
    beta = np.array([0.4, 0.9]) / (1 - np.array([0.4, 0.9]) ** 2)
    np.testing.assert_allclose(np.diag(B), beta)
    np.testing.assert_allclose(np.diag(Gf), beta * np.array([0.4, 0.9]))
    k = Affinity.kernel(("x", "y"), 0.1)
    np.testing.assert_allclose(k.matrices()[0], np.eye(2) * 100)
    both = a + k
    assert both.variables == ("edu", "age", "x", "y") and both.dim == 4
    # one variable: the cross-covariance form reduces to the scalar one
    c = Affinity.cross_covariance(("z",), [[0.5]])
    Bc, Gc, _ = c.matrices()
    np.testing.assert_allclose(Bc[0, 0], 0.5 / 0.75)
    np.testing.assert_allclose(Gc[0, 0], 0.5 ** 2 / 0.75)
    assert Affinity.from_dict(both.to_dict()) == both


def test_affinity_values_offset_and_standardize():
    sex = np.array([0, 1, 0, 1])
    age = np.array([0.0, 3.0, 1.0, 4.0])
    k = Affinity.kernel("age", 2.0, male_offset=3.0)
    np.testing.assert_allclose(k.values(lambda name: age, sex)[:, 0], [0, 0, 1, 1])
    s = Affinity.correlation(0.5, "age")
    v = s.values(lambda name: age, sex)[:, 0]
    assert abs(v.mean()) < 1e-12 and abs(v.std() - 1) < 1e-12


# -- relatedness --------------------------------------------------------------------------------

def test_ancestor_table_matches_pedigree_kinship():
    pop = _pop(Mating(), n=120, generations=3)
    ped = pop.pedigree
    rows = pop.individuals.generation_slice(3)
    ind = np.arange(rows.start, rows.stop)
    tab = ancestor_table(ped, ind, depth=2)
    rng = np.random.default_rng(0)
    a = rng.integers(0, ind.size, 400)
    b = rng.integers(0, ind.size, 400)
    keep = a != b
    a, b = a[keep], b[keep]
    # full and half sibs among the pairs, too
    mo = np.asarray(ped.mother)[ind]
    sib = np.flatnonzero(mo[:-1] == mo[1:])
    a = np.concatenate([a, sib])
    b = np.concatenate([b, sib + 1])
    got = tab.relatedness(a, b)
    want = 2 * ped.kinship(ind[a], ind[b], base_generation=1)
    np.testing.assert_allclose(got, want, atol=1e-12)
    assert (got > 0).any()


# -- choose a mate ------------------------------------------------------------------------------

def test_mate_chooser_draws_without_replacement_and_respects_a_threshold():
    rng = np.random.default_rng(3)
    nf = nm = 30
    zf, zm = rng.normal(size=nf), rng.normal(size=nm)
    pi = np.zeros((nf, nm))
    pi[0, :] = 0.5                                          # female 0 is a close relative of all

    w = PairWeights(zf, zm, [[1.0]], [[0.6]], [[0.6]], eta_f=1.0, eta_m=1.0,
                    relatedness=lambda i, j: pi[i, j], max_relatedness=0.25)
    ch = MateChooser(w)
    assert ch.choose(0, 0, rng, require=True) == -1         # every mate forbidden
    taken = [ch.choose(i, 0, rng, require=True) for i in range(1, nf)]
    assert -1 not in taken and len(set(taken)) == len(taken)
    p, p0 = PairWeights(zf, zm, [[1.0]]).conditional(0, 0, np.arange(nm))
    np.testing.assert_allclose(p.sum() + p0, 1.0)


# -- one generation of the mechanism ----------------------------------------------------------

def _baseline(**kw):
    m = 0.2
    base = dict(age_window=(18, 45), propensity_first=(eta_from_rate(m),),
                propensity_again=(eta_from_rate(m),), separation=(0.03,), fertility_level=0.25,
                fertility_year_after_birth=1.0, size="free")
    base.update(kw)
    return YearlyMating(**base)


def test_baseline_mated_probability_and_offspring():
    N, delta, m = 3000, 0.03, 0.2
    sex = (np.arange(N) % 2).astype(np.int8)
    out = _baseline().simulate(sex, np.zeros(N), np.random.default_rng(4))
    chi_sim = out.year_stats[:, 2] / (N / 2)
    chi, c = [], 0.0
    for _ in chi_sim:
        c = c * (1 - delta) + (1 - c * (1 - delta)) * m
        chi.append(c)
    assert np.max(np.abs(chi_sim - np.array(chi))) < 0.04
    kids = np.bincount(out.mother, minlength=N)[sex == 0].mean()
    assert abs(kids - 0.25 * sum(chi)) < 0.2


def test_spells_and_births_are_consistent():
    N = 2000
    rng = np.random.default_rng(5)
    sex = (np.arange(N) % 2).astype(np.int8)
    birth = np.rint(rng.normal(0, 5, N))
    model = _baseline(fertility_year_after_birth=0.0, fertility_level=0.4, separation=(0.05,))
    out = model.simulate(sex, birth, rng)
    # nobody is in two spells at once
    for who in (out.pair_female, out.pair_male):
        o = np.lexsort((out.pair_formed, who))
        same = who[o][1:] == who[o][:-1]
        assert (out.pair_formed[o][1:][same] >= out.pair_ended[o][:-1][same]).all()
    # births fall within their spell, at fertile ages, two or more years apart per mother
    p = out.birth_pair
    assert ((out.birth_year >= out.pair_formed[p]) & (out.birth_year < out.pair_ended[p])).all()
    age = out.birth_year - birth[out.mother]
    assert ((age >= 18) & (age <= 45)).all()
    o = np.lexsort((out.birth_year, out.mother))
    same = out.mother[o][1:] == out.mother[o][:-1]
    assert (np.diff(out.birth_year[o])[same] >= 2).all()
    assert out.pair_separated.sum() == out.diagnostics["separations"] > 0


@njit(cache=False)
def _reproduce_with_gap(e_pair, e_year, pf, pm, pstart, birth, phi, nu, fa, amin, fd, fn, gap, n_ind,
                        seed):
    """The reproduction kernel as it was with the integer ``birth_gap`` (before D-0226), kept
    here as the reference for the exact-reproduction test."""
    np.random.seed(seed)
    E = e_pair.shape[0]
    kids = np.zeros(n_ind, np.int64)
    last = np.full(n_ind, -(1 << 40), np.int64)
    pk = np.zeros(pf.shape[0], np.int64)
    out_p = np.empty(E, np.int64)
    out_y = np.empty(E, np.int64)
    nb = 0
    expected = 0.0
    La, Ld, Ln = fa.shape[0], fd.shape[0], fn.shape[0]
    for e in range(E):
        p = e_pair[e]
        y = e_year[e]
        f = pf[p]
        m = pm[p]
        u = np.random.random()
        if y - last[f] <= gap:
            continue
        ai = y - birth[f] - amin
        if ai < 0 or ai >= La:
            continue
        di = min(y - pstart[p], Ld - 1)
        ni = min(kids[f] + kids[m] - pk[p], Ln - 1)
        b = nu * phi[f] * phi[m] * fa[ai] * fd[di] * fn[ni]
        if b > 1.0:
            b = 1.0
        expected += b
        if u < b:
            out_p[nb] = p
            out_y[nb] = y
            nb += 1
            kids[f] += 1
            kids[m] += 1
            pk[p] += 1
            last[f] = y
    return out_p[:nb], out_y[:nb], nb, expected


def _pair_years(seed, n=1200):
    """Random mate-pair spells (one at a time per individual) as the reproduction kernel takes
    them: pair-years sorted by year."""
    rng = np.random.default_rng(seed)
    birth = rng.integers(-5, 6, n).astype(np.int64)
    males = np.arange(1, n, 2)
    pf, pm, ps, pe = [], [], [], []
    for f in range(0, n, 2):
        y = birth[f] + 18 + rng.integers(0, 6)
        while y < birth[f] + 45:
            pf.append(f)
            pm.append(int(rng.choice(males)))
            ps.append(y)
            pe.append(min(y + int(rng.integers(1, 20)), birth[f] + 46))
            y = pe[-1] + int(rng.integers(0, 3))
    pf, pm, ps, pe = (np.asarray(v, np.int64) for v in (pf, pm, ps, pe))
    lengths = pe - ps
    e_pair = np.repeat(np.arange(pf.size), lengths)
    e_year = np.repeat(ps, lengths) + (np.arange(lengths.sum())
                                       - np.repeat(np.cumsum(lengths) - lengths, lengths))
    o = np.argsort(e_year, kind="stable")
    phi = np.exp(rng.normal(-0.045, 0.3, n))
    return e_pair[o], e_year[o], pf, pm, ps, birth, phi


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_spacing_reproduces_the_integer_birth_gap_exactly(seed):
    """a = 0, b = 0 is the former birth_gap = 1 and a = 1, b = 0 the former birth_gap = 0: same
    births, same years, same expected number, for the same seed (bit for bit)."""
    from popstatgensim.mating.yearly import _kernels as K

    e_pair, e_year, pf, pm, ps, birth, phi = _pair_years(seed)
    fa = np.linspace(1.0, 0.2, 28)
    fd = 1.0 + 0.8 * np.exp(-np.arange(40) / 2.0)
    fn = np.array([1.0, 1.2, 0.35, 0.25, 0.2])
    n = birth.size
    for gap, a in ((1, 0.0), (0, 1.0)):
        fs = YearlyMating(fertility_year_after_birth=a, fertility_decay_after_birth=0.0).spacing_factor(27)
        for nu in (0.3, 0.9):
            old = _reproduce_with_gap(e_pair, e_year, pf, pm, ps, birth, phi, nu, fa, 18, fd, fn, gap,
                                      n, seed)
            new = K._reproduce(e_pair, e_year, pf, pm, ps, birth, phi, nu, fa, 18, fd, fn, fs, n, seed,
                               True)
            assert old[2] == new[2] > 0
            np.testing.assert_array_equal(old[0], new[0])
            np.testing.assert_array_equal(old[1], new[1])
            assert old[3] == new[3]
            cnt = K._reproduce(e_pair, e_year, pf, pm, ps, birth, phi, nu, fa, 18, fd, fn, fs, n, seed,
                               False)
            assert cnt[2] == new[2] and cnt[3] == new[3]


def test_spacing_factor_table_and_validation():
    f = YearlyMating(fertility_year_after_birth=0.3, fertility_decay_after_birth=0.5).spacing_factor(10)
    assert f.size == 11 and f[0] == 0.0 and f[1] == 0.3 and f[2] == 1.0
    np.testing.assert_allclose(f[2:], np.exp(-0.5 * np.arange(9)))
    f0 = YearlyMating().spacing_factor(34)
    assert f0[1] == 0.0 and (f0[2:] == 1.0).all()
    for bad in ({"fertility_year_after_birth": -0.1}, {"fertility_year_after_birth": 1.5},
                {"fertility_decay_after_birth": -0.2}, {"fertility_decay_after_birth": float("inf")}):
        with pytest.raises(ValueError):
            YearlyMating(**bad)


def test_spacing_moves_births_as_the_factor_says():
    """a > 0 allows births in the calendar year right after a birth; b > 0 makes long intervals
    rarer; neither changes when a mother's first birth happens."""
    N = 4000
    sex = (np.arange(N) % 2).astype(np.int8)

    def run(**kw):
        rng = np.random.default_rng(21)
        birth = np.rint(rng.normal(0, 5, N))
        out = _baseline(fertility_level=0.3, separation=(0.02,), **kw).simulate(sex, birth, rng)
        o = np.lexsort((out.birth_year, out.mother))
        same = out.mother[o][1:] == out.mother[o][:-1]
        first = {int(m): int(y) for m, y in zip(out.mother[o][::-1], out.birth_year[o][::-1])}
        return np.diff(out.birth_year[o])[same], first

    d0, first0 = run(fertility_year_after_birth=0.0)
    d1, _ = run(fertility_year_after_birth=1.0)
    da, _ = run(fertility_year_after_birth=0.5)
    db, firstb = run(fertility_year_after_birth=0.0, fertility_decay_after_birth=0.4)
    assert (d0 >= 2).all() and (db >= 2).all()
    assert 0 < np.mean(da == 1) < np.mean(d1 == 1)
    assert np.mean(db >= 6) < 0.6 * np.mean(d0 >= 6)
    assert first0 == firstb          # same pair-years and uniforms: first births unchanged


def test_soft_size_regulation_targets_the_expected_size():
    N = 2000
    sex = (np.arange(N) % 2).astype(np.int8)
    rng = np.random.default_rng(6)
    birth = np.rint(rng.normal(0, 5, N))
    model = _baseline(size="target", fertility_level=0.9, fertility_year_after_birth=0.0,
                      fertility_by_parity=(1.0, 1.0, 0.5, 0.2))
    out = model.simulate(sex, birth, rng, target=1500)
    d = out.diagnostics
    assert abs(d["expected"] - 1500) < 1e-3
    assert d["fertility_level"] < 0.9
    assert abs(out.n_births - 1500) < 5 * np.sqrt(1500)


def test_exact_size_draws_births_with_a_fixed_total():
    N = 2000
    sex = (np.arange(N) % 2).astype(np.int8)
    for seed in (6, 7):
        rng = np.random.default_rng(seed)
        birth = np.rint(rng.normal(0, 5, N))
        model = _baseline(size="exact", fertility_level=0.9, fertility_year_after_birth=0.0,
                          fertility_by_parity=(1.0, 1.0, 0.5, 0.2))
        out = model.simulate(sex, birth, rng, target=1500)
        assert out.n_births == 1500
        assert out.diagnostics["removed_births"] <= 2
        twins = _baseline(size="exact", twins=psg.mating.Twins(mz=0.01, dz=0.02))
        out = twins.simulate(sex, birth, rng, target=1700)
        assert out.n_births == 1700 and (out.co_twin >= 0).sum() > 0


def test_size_trajectory_table_rule_and_default():
    from popstatgensim.population import SizeTrajectory

    tr = SizeTrajectory.from_table({2: 500, 4: 800})
    assert [tr.target_size(g, default=300) for g in (1, 2, 3, 4, 9)] == [300, 500, 500, 800, 800]
    with pytest.raises(ValueError, match="starts at generation 2"):
        tr.target_size(1)
    rule = SizeTrajectory.from_rule(lambda g: 100 * 1.5 ** g, range(1, 4))
    assert rule.sizes == {"1": 150, "2": 225, "3": 338}
    with pytest.raises(Exception, match="integer >= 1"):
        SizeTrajectory(sizes={"1": 0})
    assert SizeTrajectory.from_dict(tr.to_dict()).sizes == tr.sizes


@pytest.mark.parametrize("mating, exact", [(Mating(), True),
                                           (YearlyMating(size="exact"), True),
                                           (YearlyMating(), False)])
def test_population_follows_a_target_size_trajectory(mating, exact):
    table = {1: 500, 2: 700, 3: 700}
    pop = _pop(mating, n=400, generations=3, seed=3, target_sizes=table)
    assert [pop.target_size(g) for g in (1, 2, 3, 5)] == [500, 700, 700, 700]
    sizes = pop.individuals.generation_sizes[1:]
    for got, want in zip(sizes, (500, 700, 700)):
        assert got == want if exact else abs(got - want) < 6 * np.sqrt(want)
    again = psg.Population.from_spec(pop.spec())
    np.testing.assert_array_equal(again.individuals.generation_sizes, pop.individuals.generation_sizes)
    assert pop.spec()["target_sizes"]["sizes"] == {"1": 500, "2": 700, "3": 700}
    assert "target_sizes" not in _pop(mating, n=100, generations=0).spec()


def test_target_sizes_survive_save_and_load(tmp_path):
    pop = _pop(YearlyMating(size="exact"), n=300, generations=1, seed=5,
               target_sizes={1: 350, 2: 420})
    pop.save(tmp_path / "p")
    back = psg.Population.load(tmp_path / "p")
    assert back.target_size(2) == 420
    back.run(1)
    assert back.individuals.generation_sizes[-1] == 420


def test_overrides_and_validation():
    m = YearlyMating(overrides={"2": {"fertility_level": 0.5, "separation": [0.1]}})
    assert m.for_generation(1) is m
    m2 = m.for_generation(2)
    assert m2.fertility_level == 0.5 and m2.separation == (0.1,) and m2.overrides is None
    with pytest.raises(Exception, match="unknown fields"):
        YearlyMating(overrides={"1": {"nu": 1.0}})
    with pytest.raises(Exception, match="separation"):
        YearlyMating(separation=(1.5,))
    assert isinstance(as_mating(m.to_dict()), YearlyMating)
    assert isinstance(as_mating(Mating().to_dict()), Mating)


# -- Population ---------------------------------------------------------------------------------

def test_population_runs_the_yearly_model():
    model = YearlyMating(affinity=Affinity.kernel("age", 3.0, male_offset=2.0),
                         fertility_by_age=(1.0,) * 25 + (0.4, 0.0), separation=(0.03,))
    pop = _pop(model, n=600, generations=2)
    ind = pop.individuals
    by = np.asarray(ind.attrs["birth_year"])
    assert np.isfinite(by).all()
    pop.unions.validate(ind)
    # sizes follow the target in expectation
    sizes = ind.generation_sizes
    assert all(abs(s - 600) < 6 * np.sqrt(600) for s in sizes[1:])
    # each child's birth: mother's age at it (in the parents' calendar) within the window
    rows = ind.generation_slice(2)
    mo = np.asarray(ind.mother[rows])
    age = np.asarray(ind.attrs["birth_year_mating"])[rows] - by[mo]
    assert ((age >= 16) & (age <= 50)).all()
    h = pop.mate_history
    assert isinstance(h, MatePairHistory) and h.n == pop.unions.n
    np.testing.assert_array_equal(h.female, pop.unions.mother)
    # every birth falls in a spell of its parents (latest spell formed at or before the birth)
    assert pop.log[1]["mating"]["model"] == "yearly"
    # age matching: mates' age gaps are narrow, men older (the offset is pulled toward zero by
    # who is still unmated in each year's pool)
    gap = by[h.male] - by[h.female]
    assert -2.5 < np.mean(gap) < -0.3 and np.std(gap) < 5.0


def test_population_spec_save_and_load_round_trip(tmp_path):
    model = YearlyMating(separation=(0.05,), relatedness_penalty=10.0)
    pop = _pop(model, n=300, generations=2, seed=4)
    again = psg.Population.from_spec(pop.spec())
    np.testing.assert_array_equal(again.individuals.mother, pop.individuals.mother)
    np.testing.assert_array_equal(again.individuals.attrs["birth_year"],
                                  pop.individuals.attrs["birth_year"])
    pop.save(tmp_path / "p")
    back = psg.Population.load(tmp_path / "p")
    for c in ("female", "male", "formed", "separated"):
        np.testing.assert_array_equal(getattr(back.mate_history, c), getattr(pop.mate_history, c))
    assert isinstance(back.mating, YearlyMating)


def test_family_quantities_read_the_yearly_history(tmp_path):
    from popstatgensim import quantities as Q

    pop = _pop(YearlyMating(separation=(0.05,)), n=600, generations=2, seed=8)
    h = pop.mate_history
    rows = h.spell_of_birth(pop.individuals.mother, pop.individuals.father,
                            pop.individuals.attrs["birth_year_mating"])
    born = np.asarray(pop.individuals.mother) >= 0
    assert (rows[born] >= 0).all()          # every birth falls in a spell of its parents
    sep = Q.measure(pop, "parental_separation(; within=15, se=none)", on={"generation": 2})
    rem = Q.measure(pop, "remating(; within=5, se=none)", on={"generation": 1})
    assert 0 < sep.value[0] < 1 and 0 < rem.value[0] < 1
    pop.save(tmp_path / "p")
    back = psg.Population.load(tmp_path / "p")
    sep2 = Q.measure(back, "parental_separation(; within=15, se=none)", on={"generation": 2})
    assert sep2.value[0] == sep.value[0]
    # a history attached by hand to a rounds-model population is saved too
    other = _pop(Mating(), n=100, generations=1, seed=2)
    other.mate_history = MatePairHistory(other.unions.mother, other.unions.father,
                                         np.zeros(other.unions.n), np.full(other.unions.n, np.nan))
    other.save(tmp_path / "q")
    assert psg.Population.load(tmp_path / "q").mate_history.n == other.unions.n


def test_avoid_relatives_forbids_close_kin():
    model = YearlyMating(avoid_relatives=1, separation=(0.1,))
    pop = _pop(model, n=200, generations=3, seed=2)
    ped = pop.pedigree
    g = np.asarray(pop.unions.generation)
    sel = g == 3
    k = ped.kinship(pop.unions.mother[sel], pop.unions.father[sel], base_generation=1)
    assert (k < 0.25 - 1e-9).all()


def test_location_from_structure_coordinates():
    S = psg.Structure.grid(4, 4, n=60, m=0.0)
    model = YearlyMating(affinity=Affinity.kernel(("x", "y"), 0.6))
    founders = psg.founders.Structured.grid(4, 4, n=60, fst_by_level=(0.005, 0.005))
    pop = psg.Population(genome=psg.GenomeMap.uniform(100), founders=founders, structure=S,
                         mating=model, seed=1).run(1)
    xy = np.asarray(S.coords)
    mates = pop.unions
    d_m = np.asarray(pop.individuals.deme)[mates.mother]
    d_f = np.asarray(pop.individuals.deme)[mates.father]
    dist = np.linalg.norm(xy[d_m] - xy[d_f], axis=1).mean()
    rng = np.random.default_rng(0)
    rand = np.linalg.norm(xy[rng.permutation(d_m)] - xy[d_f], axis=1).mean()
    assert dist < 0.6 * rand


def test_twins_share_a_birth_year():
    model = YearlyMating(twins=psg.mating.Twins(mz=0.1, dz=0.1))
    pop = _pop(model, n=400, generations=1)
    co = np.asarray(pop.individuals.attrs["co_twin"])
    has = co >= 0
    assert has.any()
    by = np.asarray(pop.individuals.attrs["birth_year"])
    np.testing.assert_array_equal(by[has], by[co[has]])


def test_stationary_birth_years_hold_the_spread_and_keep_spacing():
    sd = {}
    for mode in ("stationary", "exact"):
        # founders spread wider than the ages at birth (16 to 50, flat): the spread is reachable
        pop = _pop(YearlyMating(birth_years=mode, founder_birth_year=(0.0, 12.0)), n=1500,
                   generations=4, seed=11)
        ind = pop.individuals
        by = np.asarray(ind.attrs["birth_year"])
        sd[mode] = [float(by[ind.generation_slice(g)].std()) for g in range(5)]
        rows = ind.generation_slice(4)
        mo = np.asarray(ind.mother[rows])
        if mode == "stationary":
            at = np.asarray(ind.attrs["birth_year_mating"])
            assert np.isnan(at[ind.generation_slice(0)]).all()
            # whole years; sibling spacing through the mother is the calendar's
            assert np.all(by[rows] == np.round(by[rows]))
            o = np.lexsort((at[rows], mo))
            same = mo[o][1:] == mo[o][:-1]
            np.testing.assert_array_equal(np.diff(by[rows][o])[same], np.diff(at[rows][o])[same])
            # the mother's age at the birth in her calendar is within the window
            age = at[rows] - by[mo]
            assert ((age >= 16) & (age <= 50)).all()
            d = pop.log[4]["mating"]["birth_years"]
            assert 0 < d["lineage_weight"] < 1
    assert max(abs(v - sd["stationary"][0]) for v in sd["stationary"][1:]) < 0.08 * sd["stationary"][0]
    assert sd["exact"][4] > 1.3 * sd["exact"][0]
    # founders spread narrower than the ages at birth: s = 0, and the spread is the ages' from
    # the first generation on
    pop = _pop(YearlyMating(founder_birth_year=(0.0, 3.0)), n=1500, generations=3, seed=11)
    d = pop.log[1]["mating"]["birth_years"]
    assert d["lineage_weight"] == 0 and not d["reachable"] and d["sd"] > 2 * d["target_sd"]
    by = np.asarray(pop.individuals.attrs["birth_year"])
    sds = [by[pop.individuals.generation_slice(g)].std() for g in (1, 2, 3)]
    assert max(sds) < 1.08 * min(sds)


# -- efficiency changes that must not change output ---------------------------------------------

def test_size_solve_count_only_matches_collecting_draws(monkeypatch):
    """The size solve draws reproduction without birth records (``collect=False``); the count,
    the expected number and every later draw are those of collecting calls at the same seeds."""
    from popstatgensim.mating.yearly import _kernels as K

    N = 2000
    sex = (np.arange(N) % 2).astype(np.int8)
    birth = np.rint(np.random.default_rng(8).normal(0, 5, N))
    model = _baseline(size="target", fertility_level=0.9, fertility_year_after_birth=0.0,
                      fertility_by_parity=(1.0, 1.0, 0.5, 0.2))
    a = model.simulate(sex, birth, np.random.default_rng(9), target=1500)
    orig = K._reproduce
    seen = []

    def always_collect(*args):
        seen.append(args[-1])
        full = orig(*args[:-1], True)
        cnt = orig(*args)
        assert cnt[2] == full[2] and cnt[3] == full[3]
        if not args[-1]:
            assert cnt[0].size == 0 and cnt[1].size == 0
        return full

    monkeypatch.setattr(K, "_reproduce", always_collect)
    b = model.simulate(sex, birth, np.random.default_rng(9), target=1500)
    assert False in seen and seen[-1] is True
    assert a.diagnostics["fertility_level"] == b.diagnostics["fertility_level"]
    assert a.diagnostics["solve_iterations"] == b.diagnostics["solve_iterations"]
    np.testing.assert_array_equal(a.birth_pair, b.birth_pair)
    np.testing.assert_array_equal(a.birth_year, b.birth_year)


def test_sexes_by_deme_slices_match_a_scan_per_deme():
    """Offspring sexes from slice boundaries of the deme-sorted offspring equal the former scan
    of every deme (same demes in the same order, same per-deme streams)."""
    from popstatgensim.mating.model import _deme_bounds, _half_male, _sex_by_deme
    from popstatgensim.core.rng import Streams

    rng = np.random.default_rng(10)
    D = 50
    deme = np.sort(rng.choice(np.r_[0:20, 23:40, 49], 3001)).astype(np.int32)  # empty demes too
    old = np.zeros(deme.size, np.int8)
    s1 = Streams(7)
    for k in range(D):
        sel = np.flatnonzero(deme == k)
        if sel.size:
            old[sel] = _half_male(sel.size, s1.get("sex", 3, k))
    new = _sex_by_deme(deme, D, Streams(7), 3)
    np.testing.assert_array_equal(old, new)
    labels = rng.integers(0, D, 5000).astype(np.int32)
    order = np.argsort(labels, kind="stable")
    b = _deme_bounds(labels[order], D)
    for k in range(D):
        np.testing.assert_array_equal(order[b[k]:b[k + 1]], np.flatnonzero(labels == k))


def test_candidate_cost_is_linear_in_a_crowded_cell():
    """Candidate matching does O(K) work per individual whatever the occupancy of its grid cell:
    with nearly everyone in one cell, the graph stays at most 2 K edges per individual and the
    time grows about linearly with the pool (a step quadratic in a cell's occupancy would make
    the 4x pool cost about 16x)."""
    import time

    from popstatgensim.mating.yearly import _kernels as K

    ell = 1.0
    aff = Affinity.kernel(("x", "y"), ell)
    B, G, _ = aff.matrices()
    cand = Candidates(exact_below=0, k=16)

    def pool(n, rng):
        X = np.zeros((n, 2))
        far = rng.random(n) < 0.01                       # a few far away make the grid
        X[far] = rng.random((far.sum(), 2)) * 60 * ell
        X[~far] += rng.random(((~far).sum(), 2)) * 0.5 * ell
        return X

    edges = {}
    orig = K._build_graph

    def spy(cf, cm, nm):
        out = orig(cf, cm, nm)
        edges["E"], edges["nodes"] = int(out[0][-1]), cf.shape[0] + nm
        return out

    def run(n, seed):
        rng = np.random.default_rng(seed)
        Xf, Xm = pool(n, rng), pool(n, rng)
        e = np.full(n, eta_from_rate(0.3))
        qf = 0.5 * np.einsum("na,ab,nb->n", Xf, G, Xf)
        qm = 0.5 * np.einsum("na,ab,nb->n", Xm, G, Xm)
        t = time.process_time()
        mf, info = sample_matching(e, e, Xf, Xm, B, qf, qm, rng=rng, candidates=cand,
                                   names=aff.variables, widths=aff.widths())
        return time.process_time() - t, info

    K._build_graph = spy
    try:
        run(500, 0)                                       # compile
        t_small = min(run(4000, s)[0] for s in (1, 2, 3))
        big = [run(16000, s) for s in (4, 5, 6)]
        t_big = min(r[0] for r in big)
    finally:
        K._build_graph = orig
    # the automatic grid orders its variables by span in cells (here both about 60 widths), so
    # which comes first depends on the seed's data, not on the run
    assert all(sorted(r[1]["grid"]) == ["x", "y"] for r in big)
    assert edges["E"] <= 2 * cand.k * edges["nodes"] / 2 + 1
    # 4 times the pool: proportional cost gives about 4, a per-cell quadratic step 16. The bound
    # leaves room for timing noise on a shared core (the edge bound above is the exact check).
    assert t_big / t_small < 12.0, (t_small, t_big)


_HASHSEED_SCRIPT = """
import hashlib, numpy as np, popstatgensim as psg
from popstatgensim.mating.yearly import Affinity, Candidates, YearlyMating, eta_from_rate
aff = Affinity.kernel("age", 2.5, male_offset=2.5) + Affinity.kernel(("x", "y"), 0.3)
m = YearlyMating(propensity_first=(eta_from_rate(0.3),), propensity_again=(eta_from_rate(0.2),),
                 affinity=aff, relatedness_penalty=10.0, candidates=Candidates(exact_below=0, k=16),
                 founder_birth_year=(1900.0, 6.0))
S = psg.Structure.grid(6, 6, n=60, m=0.2)
F = psg.founders.Structured.grid(6, 6, n=60, fst_by_level=(0.003, 0.003, 0.003))
pop = psg.Population(genome=psg.GenomeMap.uniform(100), founders=F,
                     structure=S, mating=m, seed=5).run(2)
ind, h = pop.individuals, pop.mate_history
parts = [ind.mother, ind.father, ind.sex, ind.deme, ind.attrs["birth_year"], h.female, h.male,
         h.formed, np.nan_to_num(h.separated, nan=-1.0)]
print("G", pop.log[1]["mating"]["yearly"]["samplers"])
print("H", hashlib.sha1(b"".join(np.ascontiguousarray(np.asarray(a)).tobytes() for a in parts)).hexdigest())
"""


def test_yearly_output_does_not_depend_on_the_string_hash_seed():
    """Same seed, same output in separate processes whatever PYTHONHASHSEED (no set or hash
    order reaches the random stream): age and location matching on a grid, relatedness penalty,
    candidate sampler."""
    import os
    import subprocess
    import sys

    out = []
    for h in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=h)
        r = subprocess.run([sys.executable, "-c", _HASHSEED_SCRIPT], env=env, capture_output=True,
                           text=True, check=True)
        out.append([x for x in r.stdout.splitlines() if x.startswith("H ")][-1])
    assert out[0] == out[1]


def test_ancestor_table_with_one_known_parent():
    """Audit batch 5, #13: an ancestor with one known parent has Mendelian-sampling variance
    3/4 - F/4, so half sibs through her have relatedness 1/4 (it gave 0.1875)."""
    from popstatgensim.population.pedigree import Pedigree

    # 0: founder (F); 1: daughter of 0 with an unknown father; 4, 5: founder men;
    # 2, 3: children of 1 with 4 and with 5 (maternal half sibs)
    mo = [-1, 0, 1, 1, -1, -1]
    fa = [-1, -1, 4, 5, -1, -1]
    gen = [0, 1, 2, 2, 1, 1]
    sex = [0, 0, 0, 1, 1, 1]
    ped = Pedigree(mo, fa, gen, sex)
    ind = np.array([2, 3])
    tab = ancestor_table(ped, ind, depth=2)
    got = tab.relatedness(np.array([0]), np.array([1]))
    np.testing.assert_allclose(got, [0.25])
    np.testing.assert_allclose(got, 2 * ped.kinship(np.array([2]), np.array([3])))


def test_ancestor_table_follows_identical_twins():
    """Audit batch 5, #14: children of two identical twins are genetic half sibs (pi = 1/4)."""
    from popstatgensim.population.pedigree import Pedigree

    ped = Pedigree([-1, -1, 0, 0, -1, 4, 7, -1], [-1, -1, 1, 1, -1, 2, 3, -1],
                   [0, 0, 1, 1, 1, 2, 2, 1],
                   [0, 1, 1, 1, 0, 0, 1, 0], co_twin=[-1, -1, 3, 2, -1, -1, -1, -1],
                   twin_mz=[-1, -1, 1, 1, -1, -1, -1, -1])
    tab = ancestor_table(ped, np.array([5, 6]), depth=2)
    got = tab.relatedness(np.array([0]), np.array([1]))
    np.testing.assert_allclose(got, [0.25])
    np.testing.assert_allclose(got, 2 * ped.kinship(np.array([5]), np.array([6])))


def test_first_year_at_risk_uses_the_first_separation_entry():
    """Audit batch 5, #21: separation runs before matching, so a pair is first at risk in the
    year after it formed; that year takes separation[0] (it took separation[1], and entry 0 was
    never used)."""
    N = 3000
    sex = (np.arange(N) % 2).astype(np.int8)
    rng = np.random.default_rng(9)
    birth = np.rint(rng.normal(0, 3, N))
    model = _baseline(separation=(1.0, 0.0), fertility_level=0.1)
    out = model.simulate(sex, birth, rng)
    sep = out.pair_separated
    assert sep.any()
    # every separated pair separates in its first year at risk, and only then
    np.testing.assert_array_equal((out.pair_ended - out.pair_formed)[sep], 1)
