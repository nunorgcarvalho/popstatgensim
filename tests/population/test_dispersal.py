"""Structure.map with a Dispersal kernel, home demes, positions, places and population group
tables read by designs."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import Ascertainment, ascertain
from popstatgensim.population.structure import Dispersal, Structure


def _map(n=6000.0, **kw):
    return Structure.map(10, 8, n, 10.0, Dispersal(**{"stay": 0.5, "scale": 8.0, "long": 0.1, **kw}))


def _pop(S=None, generations=3, seed=2):
    S = _map() if S is None else S
    D = S.n_demes
    pop = psg.Population(genome=psg.GenomeMap.human_like(100),
                         founders=psg.founders.Independent(n=S.n), structure=S,
                         deme_map=np.full((1, D), 1.0 / D), seed=seed)
    pop.run(generations)
    return pop


def test_kernel_matrix_rows_and_shares():
    S = _map()
    M = S.migration_matrix()
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    d = np.sqrt(((S.coords[:, None] - S.coords[None]) ** 2).sum(-1))
    # stay plus the long moves that land at home
    np.testing.assert_allclose(np.diag(M), 0.5 + 0.1 * np.asarray(S.sizes) / S.n)
    # local moves fall with distance
    row = M[44].copy()
    row[44] = 0
    near, far = row[d[44] <= 10.5].mean(), row[d[44] > 50].mean()
    assert near > 10 * far
    assert sum(S.sizes) == 6000 and max(S.sizes) - min(S.sizes) <= 1


def test_spec_is_small_and_round_trips_and_validates():
    S = _map()
    d = S.to_dict()
    assert d["migration"] is None and d["dispersal"]["scale"] == 8.0
    assert Structure.from_dict(d) == S
    assert "dispersal" not in Structure.grid(2, 2, n=10, m=0.1).to_dict()
    with pytest.raises(Exception):
        Dispersal(stay=0.8, long=0.3)
    with pytest.raises(Exception):
        Structure(sizes=(5, 5), dispersal=Dispersal())          # no coords


def test_home_demes_follow_the_kernel():
    pop = _pop()
    ind = pop.individuals
    home = np.asarray(ind.attrs["home_deme"])
    last = ind.generation_slice(-1)
    assert (home[last] == -1).all() and (home[: last.start] >= 0).all()
    # children are born in their parents' home deme (the union's mating deme)
    kids = np.arange(ind.generation_slice(1).start, last.stop)
    mo = np.asarray(ind.mother)[kids]
    np.testing.assert_array_equal(np.asarray(ind.deme)[kids], home[mo])
    adults = np.arange(ind.generation_slice(1).start, last.start)
    stayed = (home[adults] == np.asarray(ind.deme)[adults]).mean()
    assert 0.5 < stayed < 0.62                           # stay 0.5, plus long moves home
    pos = pop.positions(adults)
    np.testing.assert_allclose(pos, pop.structure.coords[home[adults]])
    np.testing.assert_allclose(pop.positions(adults, at="birth"),
                               pop.structure.coords[np.asarray(ind.deme)[adults]])
    lp = pop.positions(np.arange(last.start, last.stop))   # never mated: birth deme
    assert np.isfinite(lp).all()


def test_places_give_nearest_point_and_distance():
    pop = _pop()
    pts = {"a": [15.0, 15.0], "b": [85.0, 65.0]}
    design = Ascertainment.from_dict({
        "name": "near", "places": {"center": {"points": pts}},
        "stages": [{"name": "reach", "at_risk": {"generation": [-2],
                                                 "attribute": {"center_distance": [None, 20.0]}}},
                   {"name": "take", "at_risk": {"stage": "reach"}, "base": {
                       "by": "center", "table": {"0": 1.0, "1": 0.0}}}]})
    assert "places" in design.to_dict()
    assert "places" not in Ascertainment.from_dict({"stages": [{"name": "s"}]}).to_dict()
    res = ascertain(pop, design, seed=3)
    g = np.flatnonzero(res.at_risk["reach"])
    xy = pop.positions(res.universe[g])
    P = np.array(list(pts.values()))
    d = np.sqrt(((xy[:, None] - P[None]) ** 2).sum(-1))
    assert (d.min(axis=1) <= 20.0).all() and g.size > 0
    members = res.members
    mxy = pop.positions(members)
    assert np.all(np.sqrt(((mxy - P[0]) ** 2).sum(-1)) <= 20.0)   # only center a takes part
    gen = np.asarray(pop.individuals.generation)
    others = np.flatnonzero(gen == gen.max() - 1)
    oxy = pop.positions(others)
    od = np.sqrt(((oxy[:, None] - P[None]) ** 2).sum(-1)).min(axis=1)
    assert res.at_risk["reach"].sum() == int((od <= 20.0).sum())


def test_population_group_tables_are_read_when_the_design_has_none():
    S = _map().replace(groups={"deme": {"share": {str(k): (1.0 if k < 40 else 0.0)
                                                  for k in range(80)}}})
    assert Structure.from_dict(S.to_dict()) == S
    pop = _pop(S, generations=2)
    stage = {"name": "s", "at_risk": {"generation": [-1]}, "base": {"by": "deme",
                                                                     "table": "share"}}
    d = Ascertainment.from_dict({"stages": [stage]})
    res = ascertain(pop, d, seed=1)
    deme = np.asarray(pop.individuals.deme)[res.members]
    assert res.members.size and (deme < 40).all()
    assert res.group_sources["deme.share"]["source"] == "population"
    assert res.digest != d.digest()
    rec = res.to_record(pop)
    assert rec.info["group_sources"]["deme.share"]["source"] == "population"
    # the design's own table wins, and the digest is the design's
    own = Ascertainment.from_dict({"groups": {"deme": {"share": {"0": 1.0}}}, "stages": [stage]})
    r2 = ascertain(pop, own, seed=1)
    assert r2.group_sources["deme.share"]["source"] == "design" and r2.digest == own.digest()
    assert (np.asarray(pop.individuals.deme)[r2.members] == 0).all()


def test_later_moves_are_fixed_per_person_and_spread_people():
    """`Structure.later_move`: residences after a move keyed by the population's seed and the
    person's index (`Population.positions` at ``"residence"``), read by `Places`."""
    from popstatgensim.cohort.ascertainment import Places
    from popstatgensim.population.structure import LaterMove

    lm = LaterMove(prob=0.3, mean=50.0)
    xy = np.zeros((20_000, 2))
    idx = np.arange(20_000)
    a = lm.apply(xy, idx, seed=1)
    np.testing.assert_array_equal(a, lm.apply(xy, idx, seed=1))           # fixed per person
    np.testing.assert_array_equal(a[5:9], lm.apply(xy[5:9], idx[5:9], seed=1))
    assert not np.array_equal(a, lm.apply(xy, idx, seed=2))   # a property of the population
    r = np.sqrt((a ** 2).sum(axis=1))
    assert np.mean(r > 0) == pytest.approx(0.3, abs=0.02)
    assert r[r > 0].mean() == pytest.approx(50.0, rel=0.05)
    with pytest.raises(Exception):
        LaterMove(prob=0.3, mean=0.0)
    S = _map(n=2000.0)
    assert "later_move" not in S.to_dict()                # the default keeps the dict it had
    Sm = S.replace(later_move=lm)
    assert Structure.from_dict(Sm.to_dict()) == Sm
    with pytest.raises(Exception):
        Structure(sizes=(5, 5), later_move=lm)            # needs coords
    still, moved = _pop(S, generations=2), _pop(Sm, generations=2)
    ids = np.arange(moved.individuals.n)
    np.testing.assert_array_equal(still.positions(ids, at="residence"),
                                  still.positions(ids, at="home"))
    home, res = moved.positions(ids, at="home"), moved.positions(ids, at="residence")
    # moves change no genealogy
    np.testing.assert_array_equal(home, still.positions(ids, at="home"))
    np.testing.assert_array_equal(res, lm.apply(home, ids, moved.seed))
    assert 0.25 < np.mean((res != home).any(axis=1)) < 0.35
    pl = Places(points={"a": [50.0, 40.0]}, at="residence")
    assert Places.from_dict(pl.to_dict()) == pl
    from popstatgensim.cohort.ascertainment import _place_columns
    cols = _place_columns(moved, {"c": pl}, ids)
    np.testing.assert_allclose(cols["c_distance"], np.sqrt(((res - [50.0, 40.0]) ** 2).sum(1)))


def test_births_follow_adults_split_exactly_and_round_trip():
    S = Structure.map(
        10, 8, 6000.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1), births="adults")
    assert S.to_dict()["births"] == "adults" and Structure.from_dict(S.to_dict()) == S
    assert "births" not in _map().to_dict()           # the default keeps the dict it had
    with pytest.raises(Exception):
        Structure(sizes=(5, 5), births="other")
    mating = np.repeat([0, 1, 2], [10, 20, 0])
    mating = np.concatenate([mating, np.full(30, 5)])
    b = S.births_for(mating)
    assert b.sum() == S.n and b[2] == 0 and b[3] == 0
    np.testing.assert_allclose(b[[0, 1, 5]], S.n * np.array([10, 20, 30]) / 60, atol=1)
    np.testing.assert_array_equal(_map().births_for(mating), _map().sizes)


def test_population_births_follow_adults():
    S = Structure.map(10, 8, 6000.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1),
                      births="adults")
    pop = _pop(S)
    ind = pop.individuals
    home = np.asarray(ind.attrs["home_deme"])
    for g in (1, 2, 3):
        kids, par = ind.generation_slice(g), ind.generation_slice(g - 1)
        assert kids.stop - kids.start == S.n            # the population size is kept
        born = np.bincount(np.asarray(ind.deme)[kids], minlength=S.n_demes)
        adults = np.bincount(home[par], minlength=S.n_demes)
        np.testing.assert_allclose(born, S.n * adults / adults.sum(), atol=1.0)



def test_births_drawn_by_unions_pool_singles_and_keep_the_size():
    from popstatgensim import profiles

    fam = profiles.population("uk_1900_1970@3").family
    S = Structure.map(10, 8, 6000.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1),
                      births="unions")
    assert Structure.from_dict(S.to_dict()) == S
    np.testing.assert_array_equal(S.births_for(np.zeros(10, int)), S.sizes)
    D = S.n_demes
    pop = psg.Population(genome=psg.GenomeMap.human_like(100),
                         founders=psg.founders.Independent(n=S.n), structure=S,
                         deme_map=np.full((1, D), 1.0 / D), seed=2,
                         mating=fam.mating(), birth_years=fam.birth_year_model())
    pop.run(3)
    ind = pop.individuals
    assert (np.asarray(ind.generation_sizes) == S.n).all()
    home = np.asarray(ind.attrs["home_deme"])
    last = ind.generation_slice(-1)
    mo = np.asarray(ind.mother)[last.start:last.stop]
    # a child is born where its mother mated
    np.testing.assert_array_equal(np.asarray(ind.deme)[last.start:last.stop], home[mo])
    # deme births vary with the unions formed there (not fixed sizes)
    born = np.bincount(np.asarray(ind.deme)[last.start:last.stop], minlength=D)
    assert born.std() > 0
    # nearly every adult of the parents' generation is in a union, as in one population
    par = ind.generation_slice(-2)
    fa = np.asarray(ind.father)[last.start:last.stop]
    in_union = np.isin(np.arange(par.start, par.stop), np.concatenate([mo, fa]))
    assert in_union.mean() > 0.7


def test_family_moves_round_trip_and_validate():
    S = Structure.map(10, 8, 6000.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1),
                      family_moves=Dispersal(stay=0.8, scale=8.0, long=0.05))
    assert S.to_dict()["family_moves"]["stay"] == 0.8 and Structure.from_dict(S.to_dict()) == S
    assert "family_moves" not in _map().to_dict()     # the default keeps the dict it had
    with pytest.raises(ValueError, match="coords"):
        Structure(sizes=(5, 5), family_moves=Dispersal())


def test_move_families_chain_and_twins():
    S = Structure.map(10, 8, 6000.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1),
                      family_moves=Dispersal(stay=0.0, scale=8.0, long=0.0))  # always move
    union = np.array([0, 0, 0, 1, 1, 2])
    deme = np.array([44, 44, 44, 10, 10, 3])
    co = np.array([-1, 2, 1, -1, -1, -1])        # children 1 and 2 of union 0 are twins
    out = S.move_families(union, deme, co, np.random.default_rng(1))
    assert out[0] == 44 and out[3] == 10 and out[5] == 3     # first births stay
    assert out[1] != 44 and out[2] == out[1]                 # a move, then the twin with it
    assert out[4] != 10
    # no moves: unchanged
    S0 = S.replace(family_moves=Dispersal(stay=1.0, scale=8.0, long=0.0))
    np.testing.assert_array_equal(S0.move_families(union, deme, co, np.random.default_rng(1)),
                                  deme)


def test_population_family_moves_separate_siblings_and_move_parents():
    fm = Dispersal(stay=0.6, scale=8.0, long=0.1)
    pop = _pop(_map().replace(family_moves=fm), generations=3)
    ind = pop.individuals
    rows = ind.generation_slice(-1)
    deme = np.asarray(ind.deme)[rows]
    un = np.asarray(ind.union)[rows]
    # siblings of one union are born in more than one deme for some unions
    split = [len(set(deme[un == u])) > 1 for u in np.unique(un)[:2000]]
    assert 0.05 < np.mean(split) < 0.8
    # every parent's home is the birth deme of one of its children
    home = np.asarray(ind.attrs["home_deme"])
    mo = np.asarray(ind.mother)[rows]
    for m in np.unique(mo)[:300]:
        assert home[m] in set(deme[mo == m].tolist())
    # without family moves every sibship is born in one deme
    pop0 = _pop(generations=3)
    rows0 = pop0.individuals.generation_slice(-1)
    d0, u0 = np.asarray(pop0.individuals.deme)[rows0], np.asarray(pop0.individuals.union)[rows0]
    assert all(len(set(d0[u0 == u])) == 1 for u in np.unique(u0)[:500])


def test_local_moves_never_land_in_empty_demes():
    sizes = [100] * 80
    sizes[45] = 0
    S = Structure.map(10, 8, sizes, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1))
    M = S.migration_matrix()
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    assert M[np.arange(80) != 45, 45].max() == 0.0
    # uniform sizes: unchanged from the plain distance kernel
    U = _map(8000.0).migration_matrix()
    d = np.sqrt(((_map().coords[:, None] - _map().coords[None]) ** 2).sum(-1))
    k = np.exp(-d / 8.0)
    np.fill_diagonal(k, 0)
    np.testing.assert_allclose(U - np.diag(np.diag(U)),
                               (0.4 * k / k.sum(1, keepdims=True) + 0.1 / 80)
                               - np.diag(np.full(80, 0.1 / 80)), atol=1e-12)


def test_balanced_kernel_keeps_uneven_deme_sizes():
    rng = np.random.default_rng(3)
    sizes = rng.integers(1, 2000, 80).tolist()
    sizes[7] = 0
    for bal, ok in ((False, False), (True, True)):
        S = Structure.map(10, 8, sizes, 10.0, Dispersal(stay=0.6, scale=12.0, long=0.05,
                                                        balance=bal))
        M = S.migration_matrix()
        w = np.asarray(S.sizes, float)
        np.testing.assert_allclose(M.sum(axis=1), 1.0)
        assert np.allclose(w @ M, w, rtol=1e-9) is ok
    live = w > 0
    F = w[:, None] * M
    np.testing.assert_allclose(F[np.ix_(live, live)], F[np.ix_(live, live)].T, rtol=1e-8,
                               atol=1e-9)
    # local moves still take each adult away with probability 1 - stay - long
    off = M.copy()
    np.fill_diagonal(off, 0)
    loc = off.sum(1) - 0.05 * (1 - w / w.sum())
    np.testing.assert_allclose(loc[live], 0.35, atol=1e-9)
    assert S.to_dict()["dispersal"]["balance"] is True
    assert Structure.from_dict(S.to_dict()) == S


def test_map_drops_empty_cells():
    sizes = [10] * 12
    sizes[0] = sizes[5] = 0
    S = Structure.map(4, 3, sizes, 5.0, Dispersal(), drop_empty=True)
    assert S.n_demes == 10 and 0 not in S.sizes
    assert "x0y0" not in S.names and "x1y1" not in S.names and S.names[0] == "x1y0"
    np.testing.assert_allclose(S.coords[0], (7.5, 2.5))


@pytest.mark.parametrize("balance", [False, True])
def test_sparse_dispersal_accuracy_and_override(balance):
    """PSGS-A5: sparse truncated local dispersal + exact rank-1 jump for D > 500 matches
    the exact dense matrix within L1 < 1e-5 per row, uses far less memory, and respects
    exact_dense=True."""
    rng = np.random.default_rng(19)
    # 25 x 25 = 625 demes (> 500 threshold), with uneven sizes and a few empty demes
    sizes = rng.integers(50, 2000, size=625).tolist()
    sizes[0] = sizes[312] = sizes[624] = 0
    d_sp = Dispersal(stay=0.5, scale=8.0, long=0.1, balance=balance)
    d_dn = Dispersal(stay=0.5, scale=8.0, long=0.1, balance=balance, exact_dense=True)
    assert "exact_dense" not in d_sp.to_dict()
    assert d_dn.to_dict()["exact_dense"] is True
    assert Dispersal.from_dict(d_dn.to_dict()) == d_dn

    S_sp = Structure.map(25, 25, sizes, 10.0, d_sp,
                         family_moves=Dispersal(stay=0.7, scale=6.0, long=0.05, balance=balance))
    S_dn = Structure.map(25, 25, sizes, 10.0, d_dn,
                         family_moves=Dispersal(stay=0.7, scale=6.0, long=0.05, balance=balance,
                                                exact_dense=True))

    sp = S_sp._migration_sparse()
    M_sp = sp.to_dense()
    M_dn = S_dn.migration_matrix()
    np.testing.assert_allclose(M_sp.sum(axis=1), 1.0, atol=1e-12)
    l1_max = float(np.abs(M_sp - M_dn).sum(axis=1).max())
    assert l1_max < 1e-5
    if balance:
        w = np.asarray(sizes, dtype=np.float64)
        np.testing.assert_allclose(w @ M_sp, w, rtol=1e-7, atol=1e-7)
    # No adult moves into empty demes via local or long moves
    assert M_sp[1:, 0].max() == 0.0 and M_sp[:-1, 624].max() == 0.0
    # Sparse path never materializes the dense matrix during migrate / move_families
    birth = rng.integers(0, 625, size=20_000, dtype=np.int32)
    mating = S_sp.migrate(birth, np.random.default_rng(7))
    assert "_kernel_cache" not in S_sp.__dict__
    assert "_migration_sparse_cache" in S_sp.__dict__
    assert mating.shape == (20_000,) and mating.dtype == np.int32
    assert not np.isin(mating[birth != 0], [0]).any()
    # Empirical transition distribution from one deme matches M_sp
    src = np.full(40_000, 300, dtype=np.int32)
    dst = S_sp.migrate(src, np.random.default_rng(11))
    emp = np.bincount(dst, minlength=625) / 40_000.0
    assert np.abs(emp - M_sp[300]).max() < 0.015
    assert emp[300] == pytest.approx(M_sp[300, 300], abs=0.015)

    # Family moves with twins also use sparse path
    union = np.repeat(np.arange(5_000, dtype=np.int64), 4)
    co = np.full(20_000, -1, dtype=np.int64)
    co[1::4] = np.arange(2, 20_000, 4)
    co[2::4] = np.arange(1, 20_000, 4)
    fm_out = S_sp.move_families(union, birth, co, np.random.default_rng(13))
    assert "_family_cache" not in S_sp.__dict__
    assert "_family_sparse_cache" in S_sp.__dict__
    np.testing.assert_array_equal(fm_out[2::4], fm_out[1::4])
    # Memory cut vs dense (D, D) matrix + cumsum
    assert sp.nbytes < M_dn.nbytes


def test_sparse_dispersal_handles_isolated_deme():
    """An isolated deme beyond 16*scale still connects to nearest live demes without NaN."""
    coords = np.vstack([
        np.column_stack([np.arange(10, dtype=float), np.zeros(10)]),
        np.array([[1000.0, 1000.0]]),
    ])
    sizes = [100] * 11
    for bal in (False, True):
        d = Dispersal(stay=0.5, scale=5.0, long=0.1, balance=bal)
        sp = d.sparse(coords, sizes)
        M = sp.to_dense()
        assert np.isfinite(M).all()
        np.testing.assert_allclose(M.sum(axis=1), 1.0, atol=1e-12)
        assert M[10, :10].sum() > 0.0
