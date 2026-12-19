"""Sex-specific recombination maps: female and male maps on `GenomeMap`, meioses on the
transmitting parent's map, per-meiosis truth, and the default path unchanged."""

import hashlib

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.genome import (
    DenseStore,
    FounderHaplotypes,
    GenomeMap,
    MosaicStore,
    draw_transmission,
)
from popstatgensim.genome.transmission import draw_site_strands
from popstatgensim.io import load_genetic_maps, load_population, read_genetic_map
from popstatgensim.study.genome import GenomeSpec

BHERER = "/n/groups/price/nuno/resources/gmap/Bherer2017_b37/raw/Refined_genetic_map_b37"


def _digest(*arrays) -> str:
    d = hashlib.sha256()
    for a in arrays:
        d.update(np.ascontiguousarray(a).tobytes())
    return d.hexdigest()[:16]


def varying_map(n_sites=400, n_chrom=4):
    """Female map denser on each chromosome's first half, male map on its second half; the
    sex-averaged map is their mean (a uniform 1 Morgan per chromosome)."""
    base = GenomeMap.uniform(n_sites, n_chrom=n_chrom, morgans=float(n_chrom))
    first = np.zeros(n_sites, dtype=bool)
    for c in range(n_chrom):
        a, b = base.chrom_sites[c], base.chrom_sites[c + 1]
        first[a:b] = base.pos_cm[a:b] < 50.0
    # piecewise linear: local female/male ratio 3 on the first half, 1/3 on the second
    p = base.pos_cm
    pf = np.where(first, 1.5 * p, 75.0 + 0.5 * (p - 50.0))
    pm = np.where(first, 0.5 * p, 25.0 + 1.5 * (p - 50.0))
    return base.with_sex_maps(pf, pm, np.full(n_chrom, 100.0), np.full(n_chrom, 100.0))


def crossover_counts(t, mp):
    """(n_gametes,) crossovers per gamete (switches at chromosome starts left out)."""
    ct = mp.chrom_ticks.astype(np.int64)
    sw = t.switches.astype(np.int64)
    gam = np.repeat(np.arange(t.n_gametes), t.n_switches)
    keep = ~np.isin(sw, ct)
    return np.bincount(gam[keep], minlength=t.n_gametes)


# -- the default path is unchanged ----------------------------------------------------------

def test_default_draws_unchanged_bit_for_bit():
    """Digests of draws and of a population made before sex-specific maps existed."""
    t = draw_transmission(GenomeMap.human_like(3000), 5000, np.random.default_rng(11))
    assert _digest(t.start, t.offsets, t.switches) == "c4a1273215cd8931"
    b = draw_site_strands(GenomeMap.uniform(300, n_chrom=6, morgans=600.0, bp_per_cm=1e3), 3000,
                          np.random.default_rng(12))
    assert _digest(b.strand_bits) == "03dd04cbf445eacc"
    pop = psg.Population(genome=GenomeMap.human_like(2000),
                         founders=psg.founders.Independent(n=300), seed=7,
                         storage_options={"crossover_draw": "stream"})
    pop.run(3)
    g = pop.genome.genotypes(np.arange(pop.genome.n_individuals))
    assert _digest(g) == "b7b7d68788a75a44"


def test_ratio_one_reproduces_the_default():
    m = GenomeMap.human_like(2000)
    m1 = m.with_sex_ratio(1.0)
    assert m1.sex_specific and not m.sex_specific
    for draw in (draw_transmission, draw_site_strands):
        assert draw(m, 999, np.random.default_rng(3)) == draw(m1, 999, np.random.default_rng(3))


def test_default_dicts_and_specs_unchanged():
    m = GenomeMap.uniform(10)
    assert m.to_dict() == {"kind": "uniform", "n_sites": 10, "n_chrom": 1, "morgans": 1.0,
                           "bp_per_cm": 1e6}
    assert "sex_ratio_fm" not in GenomeSpec.of(m).to_dict()
    arr = GenomeMap.from_arrays([0, 0], [1, 2], [0.0, 1.0])
    assert set(arr.to_dict()) == {"kind", "chrom", "pos_bp", "pos_cm", "chrom_cm", "unlinked"}
    assert set(GenomeSpec.of(arr).to_dict()) == {"kind", "chrom", "pos_bp", "pos_cm", "chrom_cm",
                                                 "unlinked"}


# -- the maps ---------------------------------------------------------------------------------

def test_ratio_shortcut_maps():
    m = GenomeMap.human_like(500).with_sex_ratio(1.6)
    np.testing.assert_allclose(m.pos_cm_female / m.pos_cm_male, 1.6)
    np.testing.assert_allclose((m.pos_cm_female + m.pos_cm_male) / 2, m.pos_cm)
    assert m.sex_morgans("female") == pytest.approx(35.6 * 2 * 1.6 / 2.6)
    assert m.sex_morgans(1) == pytest.approx(35.6 * 2 / 2.6)
    assert m.morgans == pytest.approx(35.6)
    assert m.to_dict()["sex_ratio_fm"] == 1.6 and m.to_dict()["kind"] == "human_like"
    assert m.sex_averaged() == GenomeMap.human_like(500)


@pytest.mark.parametrize("mp", [GenomeMap.uniform(50, n_chrom=2).with_sex_ratio(1.6),
                                varying_map(60, 3)])
def test_round_trips(mp):
    assert GenomeMap.from_dict(mp.to_dict()) == mp
    assert GenomeSpec.of(mp).build() == mp
    sub = mp.subset(np.arange(0, mp.n_sites, 3))
    assert sub.sex_specific
    np.testing.assert_array_equal(sub.pos_cm_female, mp.pos_cm_female[::3])
    assert mp != mp.sex_averaged()


def test_validation():
    m = GenomeMap.uniform(10)
    with pytest.raises(ValueError):
        GenomeMap.unlinked_sites(5).with_sex_ratio(1.6)
    with pytest.raises(ValueError):
        m.with_sex_ratio(0.0)
    with pytest.raises(ValueError):
        GenomeMap(m.chrom, m.pos_bp, m.pos_cm, m.chrom_cm, pos_cm_female=m.pos_cm)
    with pytest.raises(ValueError):
        m.with_sex_maps(m.pos_cm[::-1], m.pos_cm)
    with pytest.raises(ValueError):
        GenomeMap(m.chrom, m.pos_bp, m.pos_cm, m.chrom_cm, sex_ratio_fm=1.5,
                  pos_cm_female=m.pos_cm, pos_cm_male=m.pos_cm)


def test_to_sex_cm():
    mp = varying_map(400, 2)
    pos = np.array([10.0, 60.0, 80.0])          # away from the kink at 50 (between two sites)
    chrom = np.array([0, 1, 1])
    np.testing.assert_allclose(mp.to_sex_cm("female", chrom, pos), [15.0, 80.0, 90.0], atol=1e-9)
    np.testing.assert_allclose(mp.to_sex_cm("male", chrom, pos), [5.0, 40.0, 70.0], atol=1e-9)
    r = GenomeMap.uniform(100).with_sex_ratio(3.0)
    np.testing.assert_allclose(r.to_sex_cm(0, [0], [40.0]), [60.0])


# -- crossovers by sex ------------------------------------------------------------------------

@pytest.mark.parametrize("mp", [GenomeMap.human_like(2000).with_sex_ratio(1.6),
                                varying_map(800, 4)])
def test_crossover_counts_match_the_sex_map_lengths(mp):
    n = 20000
    t = draw_transmission(mp, n, np.random.default_rng(1))
    cnt = crossover_counts(t, mp)
    for k in (0, 1):
        lam = mp.sex_morgans(k)
        obs = cnt[k::2]
        assert abs(obs.mean() - lam) < 4 * np.sqrt(lam / obs.size)   # Poisson mean
        assert abs(obs.var() / lam - 1) < 0.06                         # Poisson variance


def test_crossover_positions_follow_the_local_ratio():
    """On `varying_map` the female map has 3/4 of its crossovers in each chromosome's first
    half, the male map 1/4."""
    mp = varying_map(800, 4)
    rng = np.random.default_rng(2)
    store = MosaicStore(mp, FounderHaplotypes(np.zeros((400, mp.n_sites), dtype=np.uint8)),
                        resolution="tick")
    store.add_generation(np.arange(0, 200, 2).repeat(40), np.arange(1, 200, 2).repeat(40), rng)
    x = store.crossovers(store.generation_slices[1])
    first = x["pos_cm"] < 50.0
    for k, share in ((0, 0.75), (1, 0.25)):
        sel = x["parent"] == k
        assert first[sel].mean() == pytest.approx(share, abs=0.02)
        assert sel.sum() / 4000 == pytest.approx(4.0, rel=0.05)


def test_explicit_proportional_arrays_match_the_ratio_shortcut():
    m = GenomeMap.human_like(1000)
    r = m.with_sex_ratio(1.6)
    e = m.with_sex_maps(r.pos_cm_female, r.pos_cm_male, r.chrom_cm_female, r.chrom_cm_male)
    a = draw_transmission(r, 4000, np.random.default_rng(4))
    b = draw_transmission(e, 4000, np.random.default_rng(4))
    np.testing.assert_array_equal(a.offsets, b.offsets)
    assert np.abs(a.switches.astype(np.int64) - b.switches.astype(np.int64)).max() <= 1


def test_parent_sex_argument():
    mp = GenomeMap.uniform(100, morgans=5.0).with_sex_ratio(4.0)
    t = draw_transmission(mp, 4000, np.random.default_rng(6), parent_sex=np.zeros(4000, int))
    assert crossover_counts(t, mp).mean() == pytest.approx(mp.sex_morgans(0), rel=0.05)
    with pytest.raises(ValueError):
        draw_transmission(mp, 4, np.random.default_rng(6), parent_sex=[0, 1, 2, 0])


# -- every store and resolution ---------------------------------------------------------------

def test_all_stores_agree_on_a_sex_specific_map():
    """Dense, tick- and site-resolution mosaic stores give the same genomes (as by default)."""
    mp = varying_map(200, 2)
    rng = np.random.default_rng(8)
    k = 40
    hap = rng.integers(0, 2, size=(k, mp.n_sites), dtype=np.uint8)
    out = []
    for make in (lambda f: DenseStore(mp, f, keep_last=None), lambda f: MosaicStore(mp, f, resolution="tick", crossover_draw="stream"),
                 lambda f: MosaicStore(mp, f, resolution="site", crossover_draw="stream")):
        s = make(FounderHaplotypes(hap))
        r = np.random.default_rng(9)
        s.add_generation(np.arange(0, 20, 2), np.arange(1, 20, 2), r)
        s.add_generation(np.arange(20, 30, 2), np.arange(21, 30, 2), r)
        ind = np.arange(s.n_individuals)
        out.append((s.haplotypes(ind), s.transmitted_strands(np.arange(20, 35))))
    for h, st in out[1:]:
        np.testing.assert_array_equal(h, out[0][0])
        np.testing.assert_array_equal(st, out[0][1])


def test_meiosis_truth_matches_the_haplotypes():
    mp = GenomeMap.human_like(600).with_sex_ratio(1.6)
    pop = psg.Population(genome=mp, founders=psg.founders.Independent(n=200), seed=3)
    pop.run(2)
    st = pop.genome
    ind = np.arange(200, st.n_individuals, 7)
    strands = st.transmitted_strands(ind)
    mother, father = st.parents(ind)
    hap = st.haplotypes(ind)
    for side, par in ((0, mother), (1, father)):
        ph = st.haplotypes(par)
        got = np.take_along_axis(ph, strands[:, side][:, None, :], axis=1)[:, 0]
        np.testing.assert_array_equal(got, hap[:, side])
    x = st.crossovers(ind)
    assert set(np.unique(x["parent"])) <= {0, 1}
    np.testing.assert_allclose(x["pos_cm_parent"][x["parent"] == 0],
                               x["pos_cm"][x["parent"] == 0] * 2 * 1.6 / 2.6)
    # mothers are female, fathers male, so a meiosis's map is its parent's sex
    sex = np.asarray(pop.individuals.sex)
    assert (sex[mother] == 0).all() and (sex[father] == 1).all()
    with pytest.raises(ValueError):
        st.meioses([0])


# -- IBD between half-sibs --------------------------------------------------------------------

def _half_sib_lengths(mp, n_fam=300, seed=0):
    """Mean IBD segment length (sex-averaged cM) of maternal and of paternal half-sibs."""
    k = 4 * n_fam
    store = MosaicStore(mp, FounderHaplotypes(np.zeros((2 * k, mp.n_sites), dtype=np.uint8)),
                        resolution="tick")
    # per family: women f and f+3, men f+1 and f+2; children f x f+1, f x f+2, f+3 x f+1
    f = np.arange(n_fam) * 4
    mother = np.concatenate([f, f, f + 3])
    father = np.concatenate([f + 1, f + 2, f + 1])
    store.add_generation(mother, father, np.random.default_rng(seed))
    base = store.generation_slices[1].start
    lengths = {0: [], 1: []}
    for j in range(n_fam):
        a, b, c = base + j, base + n_fam + j, base + 2 * n_fam + j
        lengths[0].append(store.ibd_segments(a, b).length_cm)   # same mother f
        lengths[1].append(store.ibd_segments(a, c).length_cm)   # same father f+1
    return {k: np.concatenate(v) for k, v in lengths.items()}


def test_half_sib_segments_through_mother_and_father():
    """With female/male ratio r, maternal half-sibs' segments end at female crossovers of two
    meioses, paternal ones at male crossovers: on a long chromosome the mean lengths are about
    100 / (2 * 2 r/(1+r)) and 100 / (2 * 2/(1+r)) sex-averaged cM, a ratio of about r."""
    r = 1.6
    mp = GenomeMap.uniform(4000, n_chrom=1, morgans=30.0).with_sex_ratio(r)
    L = _half_sib_lengths(mp)
    mat, pat = L[0].mean(), L[1].mean()
    assert mat == pytest.approx(100 / (4 * r / (1 + r)), rel=0.08)
    assert pat == pytest.approx(100 / (4 / (1 + r)), rel=0.08)
    assert pat / mat == pytest.approx(r, rel=0.12)
    # half-sibs share one haplotype over half the genome either way
    assert L[0].sum() / 300 == pytest.approx(0.5 * 3000, rel=0.05)
    assert L[1].sum() / 300 == pytest.approx(0.5 * 3000, rel=0.05)
    # and without sex-specific maps the two are the same
    L0 = _half_sib_lengths(mp.sex_averaged())
    assert L0[0].mean() == pytest.approx(L0[1].mean(), rel=0.12)


# -- saving and the genetic map loader --------------------------------------------------------

@pytest.mark.parametrize("mp", [GenomeMap.human_like(300).with_sex_ratio(1.6),
                                varying_map(300, 3)])
def test_population_save_load(tmp_path, mp):
    pop = psg.Population(genome=mp, founders=psg.founders.Independent(n=60), seed=5)
    pop.run(2)
    pop.save(tmp_path / "p")
    back = load_population(tmp_path / "p")
    assert back.map == mp
    pop.run(1)
    back.run(1)
    ind = np.arange(pop.genome.n_individuals)
    np.testing.assert_array_equal(pop.genome.genotypes(ind), back.genome.genotypes(ind))


def _write_map(path, pos, cm):
    with open(path, "w") as fh:
        fh.write("chr\tpos\trate\tcM\n")
        for p, c in zip(pos, cm):
            fh.write(f"chr1\t{p}\t0\t{c}\n")


def test_load_genetic_maps(tmp_path):
    pos = np.array([1000, 2000, 3000, 5000])
    for c in (1, 2):
        _write_map(tmp_path / f"female_chr{c}.txt", pos, [0.0, 3.0, 4.0, 8.0])
        _write_map(tmp_path / f"male_chr{c}.txt", pos, [0.0, 1.0, 2.0, 2.0])
    mp = load_genetic_maps(tmp_path, n_sites=40, chroms=[1, 2], average=None)
    assert mp.sex_specific and mp.n_chrom == 2 and mp.n_sites == 40
    np.testing.assert_allclose(mp.chrom_cm_female, [8.0, 8.0])
    np.testing.assert_allclose(mp.chrom_cm_male, [2.0, 2.0])
    np.testing.assert_allclose(mp.pos_cm, (mp.pos_cm_female + mp.pos_cm_male) / 2)
    p, c = read_genetic_map(tmp_path / "female_chr1.txt")
    np.testing.assert_array_equal(p, pos)
    sel = mp.chrom == 0
    np.testing.assert_allclose(mp.pos_cm_female[sel], np.interp(mp.pos_bp[sel], pos, c))
    avg = load_genetic_maps(tmp_path, n_sites=10, chroms=[1], average="male", female=None,
                            male=None)
    assert not avg.sex_specific and avg.chrom_cm[0] == pytest.approx(2.0)


@pytest.mark.skipif(not __import__("os").path.isdir(BHERER), reason="Bherer et al. maps not here")
def test_bherer_maps():
    mp = load_genetic_maps(BHERER, n_sites=5000)
    assert mp.sex_morgans("female") / mp.sex_morgans("male") == pytest.approx(1.57, abs=0.05)
    t = draw_transmission(mp, 6000, np.random.default_rng(1))
    cnt = crossover_counts(t, mp)
    assert cnt[0::2].mean() == pytest.approx(mp.sex_morgans(0), rel=0.02)
    assert cnt[1::2].mean() == pytest.approx(mp.sex_morgans(1), rel=0.02)


# -- the three input forms --------------------------------------------------------------------

def form_a_map():
    """Separate female and male maps on two chromosomes, with intervals of zero length in both
    maps, in the male map only and in the female map only, and a tail of each kind."""
    chrom = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    pos_bp = np.array([10, 20, 30, 40, 50, 60, 10, 20, 30, 40])
    pf = np.array([1.0, 3.0, 3.0, 5.0, 5.0, 9.0, 0.0, 2.0, 2.0, 6.0])   # [2]: 0 in both
    pm = np.array([0.5, 1.0, 1.0, 1.0, 2.0, 4.0, 0.0, 1.0, 4.0, 4.0])   # [3]: male 0; [4]: female 0
    lf = np.array([12.0, 6.0])                                         # chr 1 tail: female 0
    lm = np.array([5.0, 7.0])
    return GenomeMap.from_arrays(chrom, pos_bp, pos_cm_female=pf, pos_cm_male=pm,
                                 chrom_cm_female=lf, chrom_cm_male=lm)


def test_form_a_to_b_to_a_round_trip():
    a = form_a_map()
    np.testing.assert_allclose(a.pos_cm, (a.pos_cm_female + a.pos_cm_male) / 2)
    ratio, tail = a.sex_ratios()
    assert np.isnan(ratio[2]) and np.isposinf(ratio[3]) and ratio[4] == 0.0
    assert np.isnan(ratio[6]) and tail[1] == 0.0
    assert ratio[0] == pytest.approx(2.0) and ratio[5] == pytest.approx(2.0)
    b = a.sex_averaged().with_sex_ratios(ratio, tail)
    for k in ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male"):
        np.testing.assert_allclose(getattr(b, k), getattr(a, k), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(b.pos_cm, a.pos_cm)
    # and (b) -> (a) -> (b) where the ratio is defined
    r2, t2 = b.sex_ratios()
    ok = ~np.isnan(ratio)
    np.testing.assert_allclose(r2[ok], ratio[ok], rtol=1e-12)


def test_round_trip_on_real_maps():
    if not __import__("os").path.isdir(BHERER):
        pytest.skip("Bherer et al. maps not here")
    a = load_genetic_maps(BHERER, n_sites=3000, chroms=[1, 21])
    b = a.sex_averaged().with_sex_ratios(*a.sex_ratios())
    for k in ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male"):
        np.testing.assert_allclose(getattr(b, k), getattr(a, k), rtol=1e-9, atol=1e-9)


def test_form_b_constant_ratio_matches_the_preset():
    m = GenomeMap.human_like(300)
    b = m.with_sex_ratios(np.full(300, 1.6))
    c = m.with_sex_ratio(1.6)
    for k in ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male"):
        np.testing.assert_allclose(getattr(b, k), getattr(c, k), rtol=1e-12)
    ratio, tail = c.sex_ratios()
    np.testing.assert_allclose(ratio, 1.6)
    np.testing.assert_allclose(tail, 1.6)
    via = GenomeMap.from_arrays(m.chrom, m.pos_bp, m.pos_cm, m.chrom_cm,
                                sex_ratio_fm=np.full(300, 1.6))
    np.testing.assert_allclose(via.pos_cm_female, c.pos_cm_female, rtol=1e-12)


def test_form_b_interval_semantics():
    """The ratio splits each interval's sex-averaged length, not the cumulative position; on an
    interval of zero length any ratio (NaN too) is accepted and changes nothing."""
    m = GenomeMap.from_arrays([0, 0, 0], [1, 2, 3], [2.0, 2.0, 6.0], [8.0])
    b = m.with_sex_ratios([1.0, np.nan, 3.0])
    np.testing.assert_allclose(b.pos_cm_female, [2.0, 2.0, 2.0 + 4.0 * 1.5])
    np.testing.assert_allclose(b.pos_cm_male, [2.0, 2.0, 2.0 + 4.0 * 0.5])
    np.testing.assert_allclose(b.chrom_cm_female, [8.0 + 2.0 * 1.5])   # tail at ratio 3
    np.testing.assert_allclose(b.chrom_cm_male, [4.0 + 2.0 * 0.5])
    with pytest.raises(ValueError):
        m.with_sex_ratios([np.nan, 1.0, 1.0])       # positive-length interval needs a ratio
    with pytest.raises(ValueError):
        m.with_sex_ratios([1.0, 1.0, -1.0])


def test_the_average_is_the_mean():
    m = GenomeMap.uniform(10)
    with pytest.raises(ValueError):
        m.with_sex_maps(m.pos_cm * 2, m.pos_cm)
    knots = [(np.array([1, 10]), np.array([0.0, 1.0]))]
    with pytest.raises(ValueError):
        GenomeMap.from_genetic_maps(knots, knots, knots, n_sites=3)


def test_with_sex_ratios_refuses_an_unlinked_map():
    """Audit batch 5, #32: it returned a linked map of length 0 (unlinked was dropped)."""
    m = GenomeMap.unlinked_sites(10)
    with pytest.raises(ValueError, match="unlinked"):
        m.with_sex_ratios(np.ones(10))
