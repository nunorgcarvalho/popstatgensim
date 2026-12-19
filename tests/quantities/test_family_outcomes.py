"""Family-structure outcomes (`population.outcomes`, `quantities.family`) against brute-force
counts on small random pedigrees with half siblings and loops, and hand-made mate histories."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.mating.measure import sib_pair_counts, sibship_counts
from popstatgensim.population import outcomes as O
from popstatgensim.population.mate_history import MatePairHistory
from popstatgensim.population.pedigree import Pedigree


# -- a random pedigree: non-monogamous, so half siblings, and small, so loops ------------------

def _random_pedigree(seed, n_gen=4, size=14, unknown=0.05):
    rng = np.random.default_rng(seed)
    mother, father, gen, sex = [], [], [], []
    prev = []
    for g in range(n_gen):
        cur = []
        for k in range(size):
            s = int(k % 2)
            m = f = -1
            if g > 0:
                fem = [i for i in prev if sex[i] == 0]
                mal = [i for i in prev if sex[i] == 1]
                # few mothers and fathers: many full and half siblings
                m = int(rng.choice(fem[: max(2, len(fem) // 2)]))
                f = int(rng.choice(mal[: max(2, len(mal) // 2)]))
                if rng.random() < unknown:
                    f = -1
            cur.append(len(mother))
            mother.append(m)
            father.append(f)
            gen.append(g)
            sex.append(s)
        prev = cur
    ped = Pedigree(np.array(mother), np.array(father), np.array(gen), sex=np.array(sex))
    return ped


# -- brute force -------------------------------------------------------------------------------

def _brute(ped):
    n = ped.n
    mo, fa = ped.mother.tolist(), ped.father.tolist()

    def par(x):
        return [p for p in (mo[x], fa[x]) if p >= 0]

    def anc(x, d):
        out = {x}
        for _ in range(d):
            out = {p for y in out for p in par(y)}
        return out

    def ancestor_of(a, b, depth=8):
        return any(a in anc(b, d) for d in range(1, depth + 1))

    def full(a, b):
        return a != b and mo[a] >= 0 and fa[a] >= 0 and mo[a] == mo[b] and fa[a] == fa[b]

    def half_m(a, b):
        return a != b and mo[a] >= 0 and mo[a] == mo[b] and fa[a] >= 0 and fa[b] >= 0 and fa[a] != fa[b]

    def half_p(a, b):
        return a != b and fa[a] >= 0 and fa[a] == fa[b] and mo[a] >= 0 and mo[b] >= 0 and mo[a] != mo[b]

    def half(a, b):
        return half_m(a, b) or half_p(a, b)

    def chain_full(s):
        return [mo[s], fa[s]]

    def chain_half(s, t):
        shared = mo[s] if half_m(s, t) else fa[s]
        return [mo[s] + fa[s] - shared, shared, mo[t] + fa[t] - shared]

    def lineal_paths(x, k):
        paths = [[x]]
        for _ in range(k):
            paths = [p + [q] for p in paths for q in par(p[-1])]
        return paths

    def collateral(a, b, ua, ub, kind):
        """A path a ... s_a == sibling == s_b ... b with no repeated individual."""
        for pa in lineal_paths(a, ua):
            for pb in lineal_paths(b, ub):
                sa, sb = pa[-1], pb[-1]
                if kind == "full" and full(sa, sb):
                    nodes = pa + chain_full(sa) + pb
                elif kind == "half" and half(sa, sb):
                    nodes = pa + chain_half(sa, sb) + pb
                else:
                    continue
                if len(set(nodes)) == len(nodes):
                    if ua != ub and (ancestor_of(a, b) or ancestor_of(b, a)):
                        continue
                    return True
        return False

    rel = {}
    for a, b in itertools.permutations(range(n), 2):
        # (ego a, relative b)
        r = set()
        if b in par(a):
            r.add("parents")
        if a in par(b):
            r.add("offspring")
        if full(a, b):
            r.add("full_siblings")
        if half_m(a, b):
            r.add("maternal_half_siblings")
        if half_p(a, b):
            r.add("paternal_half_siblings")
        if b in anc(a, 2):
            r.add("grandparents")
        if a in anc(b, 2):
            r.add("grandchildren")
        if collateral(b, a, 0, 1, "full"):
            r.add("aunts_uncles")
        if collateral(b, a, 0, 1, "half"):
            r.add("half_aunts_uncles")
        if collateral(a, b, 0, 1, "full"):
            r.add("nieces_nephews")
        if collateral(a, b, 1, 1, "full"):
            r.add("first_cousins")
        if collateral(a, b, 1, 1, "half"):
            r.add("half_first_cousins")
        d1 = bool({"parents", "offspring", "full_siblings"} & r)
        d2 = bool({"grandparents", "grandchildren", "maternal_half_siblings",
                   "paternal_half_siblings", "aunts_uncles", "nieces_nephews"} & r)
        d3 = (b in anc(a, 3) or a in anc(b, 3) or "first_cousins" in r
              or collateral(a, b, 0, 1, "half") or collateral(b, a, 0, 1, "half")
              or collateral(a, b, 0, 2, "full") or collateral(b, a, 0, 2, "full"))
        if r & {"maternal_half_siblings", "paternal_half_siblings"}:
            r.add("half_siblings")
        if r & {"full_siblings", "half_siblings"}:
            r.add("siblings")
        if r & {"aunts_uncles", "half_aunts_uncles"}:
            r.add("aunts_uncles_any")
        if r & {"first_cousins", "half_first_cousins"}:
            r.add("cousins_any")
        if d1:
            r.add("degree_1")
        elif d2:
            r.add("degree_2")
        elif d3:
            r.add("degree_3")
        if d1 or d2 or d3:
            r.add("degree_1to3")
        rel[a, b] = r
    return rel


def _brute_counts(ped, ids, among=None):
    rel = _brute(ped)
    among = set(range(ped.n)) if among is None else set(int(x) for x in among)
    return {c: np.array([sum(1 for b in among if b != a and c in rel[a, b]) for a in ids])
            for c in O.KIN_CLASSES}


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_kin_counts_match_brute_force(seed):
    ped = _random_pedigree(seed)
    ids = np.arange(ped.n)
    got = O.kin_counts(ped, ids)
    want = _brute_counts(ped, ids)
    assert set(got) == set(O.KIN_CLASSES)
    for c in O.KIN_CLASSES:
        np.testing.assert_array_equal(got[c], want[c], err_msg=c)
    assert got["degree_1to3"].sum() > 0 and got["half_siblings"].sum() > 0


def test_kin_counts_among_a_cohort():
    ped = _random_pedigree(7)
    rng = np.random.default_rng(0)
    cohort = np.sort(rng.choice(ped.n, size=ped.n // 2, replace=False))
    got = O.kin_counts(ped, cohort, among=cohort)
    want = _brute_counts(ped, cohort, among=cohort)
    for c in O.KIN_CLASSES:
        np.testing.assert_array_equal(got[c], want[c], err_msg=c)


def test_kin_counts_quantity_and_series():
    ped = _random_pedigree(3)
    want = _brute_counts(ped, np.arange(ped.n))
    m = Q.measure(ped, "kin_counts(; classes=[first_cousins, degree_2])", on={"generation": "each"})
    gen = ped.generation
    for (g, c), v in zip(m.index["labels"], m.value):
        assert v == pytest.approx(want[c][gen == g].mean())
    m = Q.measure(ped, "kin_counts(; classes=siblings, summary=share_none, se=none)",
                  np.flatnonzero(gen == 2))
    assert m.value == pytest.approx((want["siblings"][gen == 2] == 0).mean())


def test_sibship_matches_pair_counts():
    ped = _random_pedigree(5, unknown=0.0)
    ids = np.flatnonzero(ped.generation == 3)
    mo, fa = ped.mother[ids], ped.father[ids]
    fs = sum(1 for a, b in itertools.combinations(ids, 2) if mo[ids == a] == mo[ids == b]
             and fa[ids == a] == fa[ids == b])
    mhs = sum(1 for a, b in itertools.combinations(range(ids.size), 2)
              if mo[a] == mo[b] and fa[a] != fa[b])
    phs = sum(1 for a, b in itertools.combinations(range(ids.size), 2)
              if fa[a] == fa[b] and mo[a] != mo[b])
    s = sibship_counts(mo, fa)
    assert (s["N_FS"], s["N_MHS"], s["N_PHS"]) == (fs, mhs, phs)
    assert sib_pair_counts(mo, fa) == (fs, mhs + phs)
    n = ids.size
    # eq. fs-per-offspring and eq. Ne-sibship
    assert s["fs_per"] == pytest.approx(s["mu_N"] - 1 + s["V_N"] / s["mu_N"])
    sm = sum(1 for a, b in itertools.permutations(range(n), 2) if mo[a] == mo[b]) / (n * (n - 1))
    sp = sum(1 for a, b in itertools.permutations(range(n), 2) if fa[a] == fa[b]) / (n * (n - 1))
    assert s["N_e"] == pytest.approx(4 / (sm + sp))
    m = Q.measure(ped, "sibship()", on={"generation": 3})
    got = dict(zip(m.index["labels"], m.value))
    assert got["N_FS"] == fs and got["N_e"] == pytest.approx(s["N_e"])


def _with_years(ped, seed=0):
    rng = np.random.default_rng(seed)
    year = np.zeros(ped.n)
    for g in range(int(ped.generation.max()) + 1):
        for i in np.flatnonzero(ped.generation == g):
            ps = [p for p in (ped.mother[i], ped.father[i]) if p >= 0]
            year[i] = (max(year[p] for p in ps) + rng.integers(18, 40)) if ps else rng.integers(0, 20)
    ped.birth_year = year                      # read as a column by QuantityContext
    return ped


def test_offspring_ages_and_mates_brute_force():
    ped = _with_years(_random_pedigree(9))
    year = ped.birth_year
    mo, fa, sex = ped.mother, ped.father, ped.sex
    fem = np.flatnonzero((ped.generation == 1) & (sex == 0))
    kids = {i: [c for c in range(ped.n) if mo[c] == i or fa[c] == i] for i in range(ped.n)}

    m = Q.measure(ped, "offspring_distribution(; top=3)", fem)
    got = dict(zip(m.index["labels"], m.value))
    k = np.array([len(kids[i]) for i in fem])
    assert got["0"] == pytest.approx((k == 0).mean()) and got["3+"] == pytest.approx((k >= 3).mean())
    assert got["mean"] == pytest.approx(k.mean())

    m = Q.measure(ped, "parent_age(; which=first)", fem)
    first = [min(year[c] for c in kids[i]) - year[i] for i in fem if kids[i]]
    assert dict(zip(m.index["labels"], m.value))["mean"] == pytest.approx(np.mean(first))
    m = Q.measure(ped, "parent_age(; which=all)", fem)
    every = [year[c] - year[i] for i in fem for c in kids[i]]
    assert dict(zip(m.index["labels"], m.value))["sd"] == pytest.approx(np.std(every))

    gen1 = np.flatnonzero(ped.generation == 1)
    pairs = {(mo[c], fa[c]) for c in range(ped.n) if mo[c] in gen1 or fa[c] in gen1
             if mo[c] >= 0 and fa[c] >= 0}
    m = Q.measure(ped, "mate_age_gap()", gen1)
    gaps = [year[a] - year[b] for a, b in pairs]
    assert dict(zip(m.index["labels"], m.value))["mean"] == pytest.approx(np.mean(gaps))
    m = Q.measure(ped, "mate_age_gap(; weight=offspring)", gen1)
    gaps = [year[mo[c]] - year[fa[c]] for c in range(ped.n)
            if (mo[c] in gen1 or fa[c] in gen1) and mo[c] >= 0 and fa[c] >= 0]
    assert dict(zip(m.index["labels"], m.value))["mean"] == pytest.approx(np.mean(gaps))

    m = Q.measure(ped, "multi_mate_parents(; sex=all)", gen1)
    n_mates = [len({mo[c] + fa[c] - i for c in kids[i] if mo[c] >= 0 and fa[c] >= 0})
               for i in gen1 if kids[i]]
    got = dict(zip(m.index["labels"], m.value))
    assert got["share"] == pytest.approx(np.mean(np.array(n_mates) >= 2))
    assert got["mean_mates"] == pytest.approx(np.mean(n_mates))


def test_birth_interval_and_sibling_gap_brute_force():
    ped = _with_years(_random_pedigree(5))
    year = ped.birth_year
    mo, fa = ped.mother, ped.father
    fem = np.flatnonzero((ped.generation == 1) & (ped.sex == 0))
    kids = {i: sorted(year[c] for c in range(ped.n) if mo[c] == i or fa[c] == i) for i in fem}
    for order in (1, 2):
        want = [k[order] - k[order - 1] for k in kids.values() if len(k) > order]
        m = Q.measure(ped, f"birth_interval(; order={order})", fem)
        got = dict(zip(m.index["labels"], m.value))
        assert got["mean"] == pytest.approx(np.mean(want)) and got["sd"] == pytest.approx(np.std(want))
    gen2 = np.flatnonzero(ped.generation == 2)
    for kind, same in (("full", lambda a, b: mo[a] == mo[b] and fa[a] == fa[b]),
                       ("maternal_half", lambda a, b: mo[a] == mo[b] and fa[a] != fa[b])):
        gaps = [abs(year[a] - year[b]) for a, b in itertools.combinations(gen2, 2)
                if mo[a] >= 0 and fa[a] >= 0 and mo[b] >= 0 and fa[b] >= 0 and same(a, b)]
        m = Q.measure(ped, f"sibling_gap(; kind={kind})", gen2)
        got = dict(zip(m.index["labels"], m.value))
        assert got["mean"] == pytest.approx(np.mean(gaps))


def _missing(v):
    """A value that is not available (a record holds NaN as None)."""
    return v is None or math.isnan(v)


def test_unavailable_without_history():
    ped = _with_years(_random_pedigree(1))
    for r in ("parental_separation()", "remating()"):
        m = Q.measure(ped, r, on={"generation": 2})
        assert _missing(m.value[0]) and m.n_units[0] == 0 and m.se_method == "none"


def test_birth_years_required():
    ped = _random_pedigree(1)
    from popstatgensim.core.errors import MissingDataError

    with pytest.raises(MissingDataError):
        Q.measure(ped, "parent_age()", on={"generation": 1})


def _hand_history():
    """Generation 0: females 0, 2, 4; males 1, 3, 5. Generation 1: offspring 6..11."""
    mother = [-1] * 6 + [0, 0, 2, 2, 4, 4]
    father = [-1] * 6 + [1, 3, 3, 3, 5, 5]
    gen = [0] * 6 + [1] * 6
    sex = [0, 1, 0, 1, 0, 1] + [0, 1] * 3
    ped = Pedigree(np.array(mother), np.array(father), np.array(gen), sex=np.array(sex))
    ped.birth_year = np.array([0, 0, 0, 0, 0, 0, 20, 30, 25, 27, 24, 26], dtype=float)
    # pair (0,1): 18-22, separated 22; (0,3): 28-; (2,3): two spells 23-28 and 26-?; (4,5) 22-50
    ped.mate_history = MatePairHistory(female=[0, 0, 2, 2, 4], male=[1, 3, 3, 3, 5],
                                       formed=[18, 28, 23, 26.5, 22],
                                       separated=[22, np.nan, 26, np.nan, 50])
    return ped


def test_spell_of_birth_and_separation():
    ped = _hand_history()
    h = ped.mate_history
    rows = h.spell_of_birth([0, 0, 2, 2, 4, 2], [1, 3, 3, 3, 5, 5], [20, 30, 25, 27, 24, 30])
    assert rows.tolist() == [0, 1, 2, 3, 4, -1]
    assert h.spell_of_birth([2], [3], [10]).tolist() == [2]          # before any spell: earliest
    # offspring: 6 (sep 2 y after), 7 (never), 8 (sep 1 y after), 9 (never), 10 (26 y), 11 (24 y)
    egos, sep = O.separation_after_birth(ped, np.arange(6, 12), ped.birth_year, h, 15)
    assert egos.tolist() == list(range(6, 12)) and sep.tolist() == [True, False, True, False,
                                                                     False, False]
    m = Q.measure(ped, "parental_separation(; within=15, se=none)", on={"generation": 1})
    assert m.value[0] == pytest.approx(2 / 6)
    m = Q.measure(ped, "parental_separation(; within=30, se=none)", on={"generation": 1})
    assert m.value[0] == pytest.approx(4 / 6)


def test_remating():
    ped = _hand_history()
    # separations: female 0 at 22 (new partner 3 at 28: 6 y), female 2 at 26 (same partner again
    # at 26.5: not a new pair), female 4 at 50 (age 50, none after)
    m = Q.measure(ped, "remating(; within=5, se=none)", on={"generation": 0})
    assert m.value[0] == pytest.approx(0.0) and m.n_units[0] == 2      # 4 is over max_age
    m = Q.measure(ped, "remating(; within=6, se=none)", on={"generation": 0})
    assert m.value[0] == pytest.approx(0.5)
    m = Q.measure(ped, "remating(; within=6, max_age=none, se=none)", on={"generation": 0})
    assert m.value[0] == pytest.approx(1 / 3) and m.n_units[0] == 3
    m = Q.measure(ped, "remating(; within=6, sex=male, se=none)", on={"generation": 0})
    # males: 1 at 22 (none after); 3 at 26 (re-formed with the same partner at 26.5, but also a
    # new pair with female 0 at 28); 5 at 50 (too old)
    assert m.value[0] == pytest.approx(0.5) and m.n_units[0] == 2


def test_history_validation():
    with pytest.raises(ValueError):
        MatePairHistory(female=[0], male=[1], formed=[10], separated=[5])
    with pytest.raises(ValueError):
        MatePairHistory(female=[0, 1], male=[1], formed=[10], separated=[5])
    h = MatePairHistory.concat([MatePairHistory(female=[0], male=[1], formed=[1], separated=[np.nan]),
                                MatePairHistory.empty()])
    assert h.n == 1


def test_population_series_runs_without_genotype_reads():
    """On a simulated population every statistic evaluates per generation; offspring counts sum
    to twice the next generation's size."""
    from popstatgensim.population import BirthYearModel

    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(5),
                         founders=psg.founders.Independent(n=400), seed=3,
                         birth_years=BirthYearModel(method="forward"))
    pop.run(3)
    ms = Q.evaluate(pop, None, [{"id": k, "quantity": q, "on": {"generation": "each"}} for k, q in (
        ("par", "offspring_distribution(; sex=all, se=none)"), ("age", "parent_age()"),
        ("gap", "mate_age_gap()"), ("mpf", "multi_mate_parents()"), ("sib", "sibship()"),
        ("kin", "kin_counts(; classes=[full_siblings, cousins_any, degree_3])"),
        ("sep", "parental_separation()"))])
    by = {m.id: dict(zip(map(tuple, m.index["labels"]), m.value)) for m in ms}
    gen = np.asarray(pop.individuals.generation)
    for g in range(3):
        # each offspring has two parents in the generation before
        assert by["par"][(g, "mean")] * (gen == g).sum() == pytest.approx(2 * (gen == g + 1).sum())
    assert by["sib"][(1, "n")] == (gen == 1).sum()
    assert _missing(by["sep"][(1, "share")])


def test_birth_interval_cap_and_quantile():
    ped = _with_years(_random_pedigree(5))
    year = ped.birth_year
    mo, fa = ped.mother, ped.father
    fem = np.flatnonzero((ped.generation == 1) & (ped.sex == 0))
    kids = {i: sorted(year[c] for c in range(ped.n) if mo[c] == i or fa[c] == i) for i in fem}
    want = np.array([k[1] - k[0] for k in kids.values() if len(k) > 1])
    cap = float(np.median(want))
    m = Q.measure(ped, f"birth_interval(; cap={cap}, quantile=0.5)", fem)
    got = dict(zip(m.index["labels"], m.value))
    kept = want[want <= cap]
    assert got["mean"] == pytest.approx(kept.mean())
    assert got["quantile"] == pytest.approx(np.quantile(kept, 0.5))
    se = dict(zip(m.index["labels"], m.se))["quantile"]
    assert se is not None and se > 0


def test_interval_quantile_whole_years():
    # one interval of k >= 1 whole years: triangular on [k - 1, k + 1], median k, density 1
    assert O.interval_quantile([3.0], 0.5, whole_years=True) == pytest.approx((3.0, 1.0))
    # same-year births: |U - U'|, median 1 - 1/sqrt(2), density 2 (1 - median)
    med = 1 - 1 / math.sqrt(2)
    assert O.interval_quantile([0.0], 0.5, whole_years=True) == pytest.approx((med, 2 * (1 - med)))
    # against simulated births uniform within their years: an approximation (it treats the
    # positions within the years as independent of the interval), within about a month here
    rng = np.random.default_rng(1)
    t0 = rng.uniform(0, 30, 200_000)
    t1 = t0 + rng.gamma(4.0, 0.8, t0.size)
    k = np.floor(t1) - np.floor(t0)
    for q in (0.25, 0.5, 0.75):
        assert O.interval_quantile(k, q, whole_years=True)[0] == pytest.approx(np.quantile(t1 - t0, q), abs=0.1)
    # it moves smoothly with the data (the plain median of whole years would not)
    a = O.interval_quantile([2.0] * 50 + [3.0] * 50, 0.5, whole_years=True)[0]
    b = O.interval_quantile([2.0] * 49 + [3.0] * 51, 0.5, whole_years=True)[0]
    assert 0 < b - a < 0.05


def test_interval_share_below_whole_years():
    # whole-year intervals: a one-year interval is all under 2 years, a two-year one half, three none
    assert O.interval_share_below([1.0, 2.0, 3.0, 3.0], 2.0, whole_years=True) == pytest.approx(0.375)
    assert O.interval_share_below([2.0], 1.5, whole_years=True) == pytest.approx(0.125)
    assert O.interval_share_below([1.0, 4.0], 2.0) == pytest.approx(0.5)
    assert math.isnan(O.interval_share_below([], 2.0))
    # against births uniform within their years
    rng = np.random.default_rng(2)
    t0 = rng.uniform(0, 30, 200_000)
    t1 = t0 + rng.gamma(4.0, 0.7, t0.size)
    k = np.floor(t1) - np.floor(t0)
    assert O.interval_share_below(k, 2.0, whole_years=True) == pytest.approx(np.mean(t1 - t0 < 2), abs=0.01)
    # the quantity's component, consistent with the quantile at the same point
    ped = _with_years(_random_pedigree(5))
    fem = np.flatnonzero((ped.generation == 1) & (ped.sex == 0))
    m = Q.measure(ped, "birth_interval(; cap=10, quantile=0.5, below=4, whole_years=true)", fem)
    got = dict(zip(m.index["labels"], m.value))
    m2 = Q.measure(ped, f"birth_interval(; cap=10, below={got['quantile']}, whole_years=true)", fem)
    assert dict(zip(m2.index["labels"], m2.value))["share_below"] == pytest.approx(0.5, abs=1e-6)
    assert 0 <= got["share_below"] <= 1



def test_birth_interval_iqr():
    # the component is the upper minus the lower quartile of the same (smoothed) intervals
    ped = _with_years(_random_pedigree(5))
    fem = np.flatnonzero((ped.generation == 1) & (ped.sex == 0))
    for wy in ("true", "false"):
        m = Q.measure(ped, f"birth_interval(; cap=10, iqr=true, whole_years={wy})", fem)
        got = dict(zip(m.index["labels"], m.value))
        q = {}
        for p_ in (0.25, 0.75):
            mq = Q.measure(ped, f"birth_interval(; cap=10, quantile={p_}, whole_years={wy})", fem)
            q[p_] = dict(zip(mq.index["labels"], mq.value))["quantile"]
        q1, q3 = q[0.25], q[0.75]
        assert got["iqr"] == pytest.approx(q3 - q1)
        assert dict(zip(m.index["labels"], m.se))["iqr"] > 0
    # the asymptotic SE against the spread over replicates (exponential intervals: IQR ln 3)
    rng = np.random.default_rng(3)
    reps = []
    for _ in range(400):
        x = rng.exponential(1.0, 2000)
        reps.append(O.interval_quantile(x, 0.75)[0] - O.interval_quantile(x, 0.25)[0])
    f1, f3 = 0.75, 0.25  # exponential density at its quartiles
    se = math.sqrt(((3 / 16) / f1**2 + (3 / 16) / f3**2 - (2 / 16) / (f1 * f3)) / 2000)
    assert np.mean(reps) == pytest.approx(math.log(3), abs=0.01)
    assert np.std(reps) == pytest.approx(se, rel=0.15)

# -- offspring distribution among women who ever mated (the 1946 Family Census check) -----------

def _census_pedigree():
    """Generation 0: women 0-3, men 4-5. Generation 1: offspring 6-8 (mother 0, 0, 1).
    Woman 0 formed one pair at 20 (kept), woman 1 one at 30 (separated at 40), woman 2 one
    childless pair at 21, woman 3 never mated."""
    mother = [-1] * 6 + [0, 0, 1]
    father = [-1] * 6 + [4, 4, 5]
    gen = [0] * 6 + [1] * 3
    sex = [0, 0, 0, 0, 1, 1] + [0, 1, 0]
    ped = Pedigree(np.array(mother), np.array(father), np.array(gen), sex=np.array(sex))
    ped.birth_year = np.array([0, 0, 0, 0, 0, 0, 22, 25, 32], dtype=float)
    ped.mate_history = MatePairHistory(female=[0, 1, 2], male=[4, 5, 4], formed=[20, 30, 21],
                                       separated=[np.nan, 40, np.nan])
    return ped


def _nan(x):
    return x is None or bool(np.isnan(x))


def _dist(ped, text):
    m = Q.measure(ped, text, on={"generation": 0})
    return dict(zip(m.index["labels"], m.value)), dict(zip(m.index["labels"], m.n_units))


def test_offspring_distribution_ever_mated():
    ped = _census_pedigree()
    v, _ = _dist(ped, "offspring_distribution(; top=3, se=none)")           # all four women
    assert (v["0"], v["1"], v["2"], v["mean"]) == pytest.approx((0.5, 0.25, 0.25, 0.75))
    v, n = _dist(ped, "offspring_distribution(; top=3, mated=ever, se=none)")
    assert (v["0"], v["1"], v["2"], v["mean"]) == pytest.approx((1 / 3, 1 / 3, 1 / 3, 1.0))
    assert v["ever_share"] == pytest.approx(0.75) and n["0"] == 3
    assert v["first_union_year"] == pytest.approx((20 + 30 + 21) / 3)
    assert v["first_union_age"] == pytest.approx((20 + 30 + 21) / 3)        # women born in year 0
    # once married and not separated: women 0 and 2
    v, _ = _dist(ped, "offspring_distribution(; top=3, mated=once_intact, se=none)")
    assert (v["0"], v["2"], v["mean"]) == pytest.approx((0.5, 0.5, 1.0))
    # audit batch 5, #34: ever_share is the share with any spell, before the other filters
    assert v["ever_share"] == pytest.approx(0.75)
    # first spell by calendar year, and by age
    v, _ = _dist(ped, "offspring_distribution(; top=3, first_union=[20, 25], se=none)")
    assert (v["0"], v["2"], v["mean"]) == pytest.approx((0.5, 0.5, 1.0))
    assert v["ever_share"] == pytest.approx(0.75)
    v, _ = _dist(ped, "offspring_distribution(; top=3, first_union_age=[25, 40], se=none)")
    assert (v["1"], v["mean"]) == pytest.approx((1.0, 1.0)) and v["first_union_year"] == 30
    v, n = _dist(ped, "offspring_distribution(; top=3, first_union=[100, 110], se=none)")
    assert n["0"] == 0 and _nan(v["mean"])
    # births recorded by a census date: woman 0's second birth (year 25) and woman 1's (32) are not
    v, _ = _dist(ped, "offspring_distribution(; top=3, mated=ever, until=23, se=none)")
    assert (v["0"], v["1"], v["mean"]) == pytest.approx((2 / 3, 1 / 3, 1 / 3))
    v, _ = _dist(ped, "offspring_distribution(; top=3, until=23, se=none)")     # no history needed
    assert v["mean"] == pytest.approx(0.25)


def test_offspring_distribution_ever_mated_unavailable_and_options():
    ped = _census_pedigree()
    ped.mate_history = None
    v, n = _dist(ped, "offspring_distribution(; mated=ever)")
    assert _nan(v["0"]) and _nan(v["ever_share"]) and n["0"] == 0
    ped = _census_pedigree()
    with pytest.raises(ValueError):
        Q.measure(ped, "offspring_distribution(; mated=sometimes)", on={"generation": 0})
    with pytest.raises(ValueError):
        Q.measure(ped, "offspring_distribution(; mated=ever, sex=all)", on={"generation": 0})
    # men: only man 4 has two pairs-worth of offspring; the male members are 4 and 5
    m = Q.measure(ped, "offspring_distribution(; sex=male, top=3, mated=ever, se=none)",
                  on={"generation": 0})
    v = dict(zip(m.index["labels"], m.value))
    assert v["mean"] == pytest.approx(1.5) and v["first_union_year"] == pytest.approx(25.0)
