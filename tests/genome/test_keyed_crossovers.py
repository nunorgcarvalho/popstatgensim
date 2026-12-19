"""Keyed crossovers (``MosaicStore(crossover_draw="keyed")``, D-0096): each meiosis from its own
counter-based generator, drawn on lookup. A gamete's record depends on the generation's key and
the gamete only, so any request order or batch gives the same genomes; the law is that of the
stream draw (Haldane, or the gamma-renewal model with interference), the numbers differ."""

import warnings

import numpy as np
import pytest
from scipy import stats

import popstatgensim as psg
from popstatgensim.genome import FounderHaplotypes, GenomeMap, MosaicStore, recombination_fraction
from popstatgensim.genome import kernels as K
from popstatgensim.genome import transmission as tmod
from popstatgensim.genome.store import KeyedFullDraw
from popstatgensim.genome.transmission import (
    KeyedTransmission,
    draw_keyed_transmission,
    draw_transmission,
    strand_bits_of,
)

from genome.test_genome_store import tricky_map

Z = 6.0
KEY = np.array([0x9E3779B97F4A7C15, 0xD1B54A32D192ED03], dtype=np.uint64)


def _maps():
    base = GenomeMap.uniform(300, n_chrom=3, morgans=3.0)
    return {
        "haldane": GenomeMap.human_like(800, 22),
        "nu4": GenomeMap.human_like(800, 22).with_interference(4),
        "nu0.6": GenomeMap.uniform(200, 2, 1.5).with_interference(0.6),
        "tricky": tricky_map(),
        "sex_nu4": base.with_sex_ratios(np.where(base.pos_cm < 50, 3.0, 1 / 3)).with_interference(4),
        "sex_prop": base.with_sex_ratio(1.6),
    }


# -- the generator -------------------------------------------------------------------------------

def test_philox_is_numpys():
    rng = np.random.default_rng(0)
    for _ in range(20):
        key = rng.integers(0, 2**64, size=2, dtype=np.uint64)
        child, parent = int(rng.integers(0, 2**40)), int(rng.integers(0, 2))
        bg = np.random.Philox(counter=np.array([0, 0, child, parent], dtype=np.uint64), key=key)
        assert np.array_equal(K.philox_raw(key[0], key[1], child, parent, 41), bg.random_raw(41))
    # Generator.random() is (raw >> 11) * 2**-53
    g = np.random.Generator(np.random.Philox(counter=np.array([0, 0, 5, 1], dtype=np.uint64),
                                             key=KEY))
    raw = K.philox_raw(KEY[0], KEY[1], 5, 1, 9)
    assert np.array_equal(g.random(9), (raw >> np.uint64(11)) * 2.0**-53)


# -- a gamete's record is a function of the key and the gamete -----------------------------------

@pytest.mark.parametrize("name", list(_maps()))
def test_any_subset_order_and_batch_gives_the_same_records(name, monkeypatch):
    m = _maps()[name]
    n = 3000
    full = draw_keyed_transmission(m, KEY, np.arange(n))
    rng = np.random.default_rng(1)
    sub = rng.choice(n, size=400, replace=True)              # repeats, any order
    assert draw_keyed_transmission(m, KEY, sub) == full.take(sub)
    # site resolution: the strands of the same meioses
    assert draw_keyed_transmission(m, KEY, sub, site=True) == strand_bits_of(full.take(sub), m)
    # chunking and the per-gamete buffer change nothing
    monkeypatch.setattr(tmod, "DRAW_CHUNK", 97)
    monkeypatch.setattr(tmod, "UNIFORM_BLOCK", 50)
    monkeypatch.setattr(tmod, "_keyed_cap", lambda e: 2)     # nearly every gamete overflows
    assert draw_keyed_transmission(m, KEY, np.arange(n)) == full
    # another key, other records
    assert draw_keyed_transmission(m, KEY + np.uint64(1), np.arange(n)) != full


def test_keyed_record_placeholder():
    m = _maps()["nu4"]
    kt = KeyedTransmission(m, KEY, 600)
    full = kt.full()
    rows = np.array([5, 4, 5, 599, 0])
    assert kt.take(rows) == full.take(rows)
    sel = kt.select(rows)                                    # undrawn: twins take co-twin rows
    assert isinstance(sel, KeyedTransmission) and sel.n_gametes == 5
    assert sel.full() == full.take(rows)
    assert sel.take([2, 0]) == full.take([5, 5])
    assert kt.with_site(True).take(rows) == strand_bits_of(full.take(rows), m)


# -- the law: the same as the stream draw ------------------------------------------------------------

def _counts(t, m, g):
    """(g, C) crossovers per gamete and chromosome (boundary switches left out) and the
    crossovers' fractions along their chromosome."""
    ct = m.chrom_ticks.astype(np.int64)
    sw = t.switches.astype(np.int64)
    keep = ~np.isin(sw, ct[1:-1])
    gam = np.repeat(np.arange(g), t.n_switches)[keep]
    sw = sw[keep]
    chrom = np.searchsorted(ct, sw, side="right") - 1
    n = np.zeros((g, m.n_chrom))
    np.add.at(n, (gam, chrom), 1)
    frac = (sw - ct[chrom]) / (ct[chrom + 1] - ct[chrom])
    return n, frac, chrom


@pytest.mark.parametrize("nu", [None, 4.0])
def test_counts_and_positions_match_the_stream_draw(nu):
    m = GenomeMap.human_like(500, 22).with_interference(nu)
    g = 40_000
    keyed = draw_keyed_transmission(m, KEY, np.arange(g))
    stream = draw_transmission(m, g, np.random.default_rng(3))
    nk, fk, ck = _counts(keyed, m, g)
    ns, fs, cs = _counts(stream, m, g)
    lam = m.chrom_cm / 100
    se = np.sqrt(lam / g)
    assert np.all(np.abs(nk.mean(axis=0) - lam) < Z * se)
    assert np.all(np.abs(nk.mean(axis=0) - ns.mean(axis=0)) < Z * np.sqrt(2) * se)
    if nu is None:                                          # Poisson: variance = mean
        assert np.all(np.abs(nk.var(axis=0) / lam - 1) < 0.06)
    else:                                                   # less variable, as the stream draw
        assert np.all(nk.var(axis=0) < 0.85 * lam)
        assert np.all(np.abs(nk.var(axis=0) - ns.var(axis=0)) < 0.06 * lam)
    # positions: same distribution along the chromosome as the stream draw (and uniform)
    for c in (0, 7, 21):
        assert stats.ks_2samp(fk[ck == c], fs[cs == c]).pvalue > 1e-4
        if nu is None:
            assert stats.kstest(fk[ck == c], "uniform").pvalue > 1e-4
    # chromosome-boundary switches: fair coins
    on = np.isin(keyed.switches, m.chrom_ticks[1:-1]).sum() / (g * (m.n_chrom - 1))
    assert abs(on - 0.5) < Z * np.sqrt(0.25 / (g * (m.n_chrom - 1)))
    assert abs(keyed.start.mean() - 0.5) < Z * np.sqrt(0.25 / g)


@pytest.mark.parametrize("nu", [None, 1.0, 4.0])
def test_recombination_fraction_is_the_map_function(nu):
    m = GenomeMap.uniform(201, 1, 2.0).with_interference(nu)
    g = 60_000
    t = draw_keyed_transmission(m, KEY, np.arange(g))
    sites = np.array([0, 10, 25, 50, 100, 200])
    st = t.strand(m.ticks[sites])
    d = (m.pos_cm[sites[1:]] - m.pos_cm[0]) / 100
    rec = (st[:, 1:] != st[:, :1]).mean(axis=0)
    r = recombination_fraction(d, nu if nu is not None else 1.0)
    assert np.all(np.abs(rec - r) < Z * np.sqrt(r * (1 - r) / g))


def test_sex_specific_maps_use_the_parents_map():
    m = _maps()["sex_nu4"]
    g = 60_000
    t = draw_keyed_transmission(m, KEY, np.arange(g))
    for sex in (0, 1):                                     # gamete 2j maternal, 2j+1 paternal
        tt = t.take(np.arange(sex, g, 2))
        inner = ~np.isin(tt.switches, m.chrom_ticks[1:-1])
        n = tt.n_gametes
        assert abs(inner.sum() / n - m.sex_morgans(sex)) < Z * np.sqrt(m.sex_morgans(sex) / n)
        sites = np.array([0, 20, 50, 80, 99])
        st = tt.strand(m.ticks[sites])
        pos = m.sex_map(sex)[0][sites] / 100
        rec = (st[:, 1:] != st[:, :1]).mean(axis=0)
        r = recombination_fraction(pos[1:] - pos[0], 4.0)
        assert np.all(np.abs(rec - r) < Z * np.sqrt(r * (1 - r) / n))


# -- the store ----------------------------------------------------------------------------------

def _run(stores, map, rng, n_gen=6, sizes=(30, 45, 25, 40)):
    """Identical random generations (overlapping, some selfing) given to every store with the
    same meiosis generator, so keyed stores draw the same keys."""
    s0 = stores[0]
    for g in range(n_gen):
        n = sizes[g % len(sizes)]
        last = s0.generation_slices[-1]
        mother = rng.integers(last.start, last.stop, size=n)
        father = rng.integers(last.start, last.stop, size=n)
        flip = rng.random(n) < 0.2
        father[flip] = rng.integers(0, last.stop, size=flip.sum())
        seed = int(rng.integers(2**31))
        for s in stores:
            s.add_generation(mother, father, np.random.default_rng(seed))


@pytest.mark.parametrize("resolution", ["tick", "site"])
@pytest.mark.parametrize("nu", [None, 4.0])
def test_keyed_store_is_the_same_whatever_composes_when(resolution, nu):
    rng = np.random.default_rng(5)
    if resolution == "tick":
        map = tricky_map().with_interference(nu)
    else:
        map = GenomeMap.uniform(60, n_chrom=3, morgans=40.0).with_interference(nu)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(60, map.n_sites), dtype=np.uint8))
    stores = {c: MosaicStore(map, fh, resolution=resolution, compose=c, crossover_draw="keyed",
                             mosaic_cache=2) for c in ("eager", "on_demand", "auto")}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _run(list(stores.values()), map, rng)
    assert [x.category for x in w] == [KeyedFullDraw]       # the eager store, once
    assert stores["eager"].keyed_full_draws == list(range(1, 7))
    assert stores["on_demand"].keyed_full_draws == []
    eager = stores["eager"]
    n = eager.n_individuals
    last = eager.generation_slices[-1]
    reqs = [np.arange(last.start, last.stop)[::5], rng.choice(n, 40, replace=False),
            rng.permutation(n)]
    for req in reqs:
        ref = eager.genotypes(req)
        for st in stores.values():
            assert np.array_equal(st.genotypes(req), ref)
            assert st.mosaics(req) == eager.mosaics(req)
    u = np.unique(reqs[1])
    pairs = np.column_stack([u[:-1], u[1:]])
    ref = eager.ibd_sharing(pairs)
    for st in stores.values():
        assert np.array_equal(st.ibd_sharing(pairs).kinship, ref.kinship)
    # records: lookups, a whole generation, and per-individual meioses agree
    st = stores["on_demand"]
    for g in (1, 4, 6):
        t = st.transmission(g)
        sl = st.generation_slices[g]
        local = np.arange(sl.stop - sl.start)
        assert t == eager.transmission(g)
        mei = st.meioses(np.arange(sl.start, sl.stop)[::-1])
        rows = np.column_stack([2 * local[::-1], 2 * local[::-1] + 1]).reshape(-1)
        assert mei == t.take(rows) or (resolution == "site")
    assert st.crossovers(u[u >= st.generation_slices[1].start])["tick"].size > 0 \
        or resolution == "site"


def test_keyed_is_the_default_and_differs_from_stream():
    rng = np.random.default_rng(9)
    map = GenomeMap.human_like(400, 22)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(80, map.n_sites), dtype=np.uint8))
    default = MosaicStore(map, fh)
    stream = MosaicStore(map, fh, crossover_draw="stream")
    keyed = MosaicStore(map, fh, crossover_draw="keyed")
    _run([default, stream, keyed], map, rng, n_gen=3)
    assert default.crossover_draw == "keyed" and stream.crossover_draw == "stream"
    every = np.arange(stream.n_individuals)
    assert np.array_equal(keyed.genotypes(every), default.genotypes(every))
    assert not np.array_equal(stream.genotypes(every), default.genotypes(every))
    with pytest.raises(ValueError, match="crossover_draw"):
        MosaicStore(map, fh, crossover_draw="lazy")


def test_tracked_sites_fall_back_to_a_full_draw_with_the_same_genomes():
    rng = np.random.default_rng(4)
    map = GenomeMap.human_like(300, 22).with_interference(4)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(60, map.n_sites), dtype=np.uint8))
    plain = MosaicStore(map, fh, crossover_draw="keyed", compose="on_demand")
    tracked = MosaicStore(map, fh, crossover_draw="keyed", compose="on_demand")
    sites = np.sort(rng.choice(map.n_sites, 25, replace=False))
    tracked.track_sites(sites)
    with pytest.warns(KeyedFullDraw, match="drawn in full"):
        _run([plain, tracked], map, rng, n_gen=4)
    assert tracked.keyed_full_draws == [1, 2, 3, 4] and plain.keyed_full_draws == []
    last = tracked.generation_slices[-1]
    ids = np.arange(last.start, last.stop)
    assert np.array_equal(tracked.genotypes(ids, sites), plain.genotypes(ids, sites))
    assert np.array_equal(tracked.genotypes(ids), plain.genotypes(ids))


def test_identical_twins_share_keyed_gametes():
    rng = np.random.default_rng(2)
    map = GenomeMap.human_like(300, 22)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(40, map.n_sites), dtype=np.uint8))
    st = MosaicStore(map, fh, crossover_draw="keyed")
    mother = np.array([0, 0, 2, 4])
    father = np.array([1, 1, 3, 5])
    st.add_generation(mother, father, np.random.default_rng(1), clone=np.array([-1, 0, -1, -1]))
    kids = np.arange(20, 24)
    g = st.genotypes(kids)
    assert np.array_equal(g[0], g[1]) and not np.array_equal(g[0], g[2])
    m = st.meioses(kids[:2])
    assert m.take([0, 1]) == m.take([2, 3])


# -- the population -----------------------------------------------------------------------------

def _pop(crossovers, seed=3, **kw):
    return psg.Population(psg.GenomeMap.human_like(300, 22).with_interference(4),
                          psg.founders.Independent(n=200, afs=np.full(300, 0.3)), seed=seed,
                          storage_options={"crossover_draw": crossovers}, **kw)


def test_population_keyed_is_reproducible_and_lazy():
    a, b = _pop("keyed"), _pop("keyed")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # no fallback without traits
        a.run(5)
        b.run(5)
    assert a.genome.crossover_draw == "keyed" and a.genome.keyed_full_draws == []
    sample = np.arange(a.genome.generation_slices[-1].start, a.genome.n_individuals)[::9]
    ga = a.genome.genotypes(sample)
    # b reads everyone first, in another order: the sample's genomes are the same
    every = np.arange(b.genome.n_individuals)[::-1]
    b.genome.genotypes(every)
    assert np.array_equal(b.genome.genotypes(sample), ga)
    s = _pop("stream")
    s.run(5)
    assert np.array_equal(s.individuals.mother, a.individuals.mother)   # same pedigree
    assert not np.array_equal(s.genome.genotypes(sample), ga)          # other numbers


def test_population_with_traits_falls_back_clearly():
    p = _pop("keyed", mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)))
    p.add_trait("y", psg.Additive(var=0.5, n_causal=30), psg.Noise(var=0.5))
    with pytest.warns(KeyedFullDraw):
        p.run(3)
    assert p.genome.keyed_full_draws == [1, 2, 3]


def test_redraw_founders_keeps_keyed_transmissions():
    a = _pop("keyed")
    a.run(3)
    b = a.redraw_founders(5)
    for g in (1, 2, 3):
        assert b.genome.transmission(g) == a.genome.transmission(g)
    assert isinstance(b.genome._records[3], KeyedTransmission)


def test_save_and_load_keyed(tmp_path):
    a = _pop("keyed")
    a.run(3)
    a.save(tmp_path / "p")
    b = psg.Population.load(tmp_path / "p")
    ids = np.arange(a.genome.n_individuals)
    assert np.array_equal(b.genome.genotypes(ids), a.genome.genotypes(ids))


def test_keyed_is_the_population_default_and_the_mode_is_recorded(tmp_path):
    def make(**kw):
        return psg.Population(psg.GenomeMap.human_like(300, 22),
                              psg.founders.Independent(n=100, afs=np.full(300, 0.3)), seed=3, **kw)

    d = make()
    assert d.genome.crossover_draw == "keyed" and d.storage_options["crossover_draw"] == "keyed"
    assert d.spec()["storage_options"]["crossover_draw"] == "keyed"
    s = make(storage_options={"crossover_draw": "stream"})
    assert s.genome.crossover_draw == "stream"
    assert s.spec()["storage_options"]["crossover_draw"] == "stream"
    d.run(2)
    d.save(tmp_path / "d")
    assert psg.Population.load(tmp_path / "d").genome.crossover_draw == "keyed"
    s.run(2)
    s.save(tmp_path / "s")
    assert psg.Population.load(tmp_path / "s").genome.crossover_draw == "stream"


def test_the_fallback_warning_says_why():
    p = _pop("keyed", mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)))
    p.add_trait("y", psg.Additive(var=0.5, n_causal=30), psg.Noise(var=0.5))
    with pytest.warns(KeyedFullDraw, match="feed back into mating.*'crossover_draw': 'stream'"):
        p.run(1)


def test_deferred_traits_preserve_keyed_and_match_eager_bit_for_bit(tmp_path):
    """PSGS-E4: traits attached to a neutral run-in do not call `track_sites` or trigger
    `KeyedFullDraw`, deferring evaluation until requested while matching eager evaluation
    bit-for-bit across cohorts, earlier generations, frozen parameters, save/load, age mating,
    two-phase AM transitions, and empty/founder lookups."""
    from helpers.populations import same_population

    arch = psg.Architecture()
    arch.trait(
        "y",
        psg.Additive(var=0.4, n_causal=40),
        psg.ParentalGenetic(var=0.1, n_causal=40),
        psg.Group(by="sibship", var=0.1),
        psg.Noise(var=0.4),
    )
    arch.correlate("y.additive", "y.parental_genetic", r=0.4)

    # 1. Neutral run-in stays keyed with zero warnings and no tracked_sites
    with warnings.catch_warnings():
        warnings.simplefilter("error", KeyedFullDraw)
        lazy = _pop("keyed", seed=17, traits=arch)
        lazy.run(4)
    assert lazy.genome.keyed_full_draws == []
    assert lazy.genome.tracked_sites is None
    assert lazy._pending_trait_gens == {0, 1, 2, 3, 4}
    assert lazy.values.traits() == ["y"]
    assert lazy.values.has("y", "additive") and lazy.values.has("y", None)

    # Eager reference (forced via a no-op recorder so every gen evaluates eagerly)
    eager = _pop("keyed", seed=17, traits=arch)
    eager._ensure_traits_for(None)
    eager.run(4, recorders={"noop": lambda pop, g: None})

    # Empty cohort and founder parents_mean on fully pending population
    assert psg.Cohort(lazy, []).phenotype("y").shape == (0,)
    assert np.isnan(lazy.values.get("y", None, individuals=lazy.individuals.generation_slice(0),
                                    relation="parents_mean")).all()
    assert lazy._pending_trait_gens == {0, 1, 2, 3, 4}

    # Reading ONLY gen 4 materializes ONLY gen 4 and matches eager bit-for-bit
    np.testing.assert_array_equal(lazy.cohort(generation=4).phenotype("y"),
                                  eager.cohort(generation=4).phenotype("y"))
    assert lazy._pending_trait_gens == {0, 1, 2, 3}
    # Reading an earlier generation (gen 2) matches bit-for-bit
    np.testing.assert_array_equal(lazy.cohort(generation=2).phenotype("y"),
                                  eager.cohort(generation=2).phenotype("y"))
    assert lazy._pending_trait_gens == {0, 1, 3}
    # Full values / save / load round-trip matches eager bit-for-bit
    p_save = lazy.save(tmp_path / "lazy_pop")
    assert lazy._pending_trait_gens == set()
    same_population(lazy, eager)
    same_population(psg.Population.load(p_save), eager)

    # 2. Frozen-parameter traits (Threshold + Covariate standardize + Interaction) freeze at
    #    the exact first valid generation without enabling track_sites or KeyedFullDraw
    farch = psg.Architecture()
    farch.trait(
        "d",
        psg.Additive(var=0.5, n_causal=30),
        psg.Group(by="sibship", var=0.1),
        psg.Covariate(attr="sex", coef=0.2, standardize=True),
        psg.Interaction(a="d.group_sibship", b="d.additive", coef=0.15),
        psg.Noise(var=0.25),
        link=psg.Threshold(prevalence=0.2),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", KeyedFullDraw)
        flazy = _pop("keyed", seed=19, traits=farch)
        flazy.run(4)
    assert flazy.genome.keyed_full_draws == []
    assert flazy.genome.tracked_sites is None
    assert flazy._pending_trait_gens == {2, 3, 4}      # gen 0 & gen 1 froze parameters cleanly
    feager = _pop("keyed", seed=19, traits=farch)
    feager._ensure_traits_for(None)
    feager.run(4, recorders={"noop": lambda pop, g: None})
    assert flazy.architecture.frozen == feager.architecture.frozen
    same_population(flazy, feager)

    # 3. Two-phase run: neutral run-in (lazy) -> assortative mating (eager) matches eager
    with warnings.catch_warnings():
        warnings.simplefilter("error", KeyedFullDraw)
        two = _pop("keyed", seed=23, traits=arch)
        two.run(2)
    assert two.genome.keyed_full_draws == []
    with pytest.warns(KeyedFullDraw):
        two.run(2, mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.4)))
    ref = _pop("keyed", seed=23, traits=arch)
    ref._ensure_traits_for(None)
    ref.run(2, recorders={"noop": lambda pop, g: None})
    ref.run(2, mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.4)))
    same_population(two, ref)

    # 4. Age-assortative mating (reading non-trait source "age") stays lazy
    from popstatgensim.population.ages import BirthYearModel

    by_model = BirthYearModel(method="forward")
    age_am = psg.Mating(assortment=psg.Assortment(on="age", r=0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error", KeyedFullDraw)
        ap = _pop("keyed", seed=29, traits=arch, mating=age_am, birth_years=by_model)
        ap.run(3)
    assert ap.genome.keyed_full_draws == []
    assert ap.genome.tracked_sites is None


def test_keyed_gamma_is_gamma_distributed():
    """Audit batch 5, #7: Marsaglia and Tsang's log test uses the same uniform as the squeeze
    (it used ``1 - u``, which inflated the variance: +4% at shape 1)."""
    stats = pytest.importorskip("scipy.stats")
    for shape, seed in ((1.0, 3), (4.0, 4), (0.5, 5)):
        x = K.keyed_gamma_draws(KEY[0], KEY[1], seed, 1, shape, 2.0, 300_000)
        assert stats.kstest(x, "gamma", args=(shape, 0, 2.0)).pvalue > 1e-3
        assert x.var() == pytest.approx(shape * 4.0, rel=0.02)


def test_keyed_poisson_large_means_and_extreme_uniforms():
    """Audit batch 5, #23: no underflow of exp(-lam) at large means (it gave 1 for lam >= 745);
    small means draw exactly as before (one uniform, inversion)."""
    x = K.keyed_poisson_draws(KEY[0], KEY[1], 7, 1, 2000.0, 20_000)
    assert x.mean() == pytest.approx(2000.0, rel=0.005)
    assert x.var() == pytest.approx(2000.0, rel=0.05)
    small = K.keyed_poisson_draws(KEY[0], KEY[1], 8, 1, 1.7, 50_000)
    raw = K.philox_raw(KEY[0], KEY[1], 8, 1, 50_000)
    u = (raw >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    stats = pytest.importorskip("scipy.stats")
    ref = stats.poisson.ppf(u, 1.7)
    ref = np.where(stats.poisson.cdf(ref, 1.7) <= u, ref + 1, ref)   # smallest k with F(k) > u
    assert np.mean(small == ref) > 0.9999
