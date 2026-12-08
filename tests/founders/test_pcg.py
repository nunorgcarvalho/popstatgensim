"""The compiled PCG64 / PCG64DXSM reproduce numpy's bit for bit, and founder allele pieces drawn
on demand equal the corresponding slices of the full draw."""

import numpy as np
import pytest

from popstatgensim.founders import Independent, Structured
from popstatgensim.founders import _pcg
from popstatgensim.founders import base as base_mod
from popstatgensim.genome import GenomeMap

BIT_GENERATORS = [np.random.PCG64, np.random.PCG64DXSM]
MASK128 = (1 << 128) - 1


def _random_states(cls, n, seed):
    """Bit generators of type ``cls`` in arbitrary states (random 128-bit state, odd inc)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        st = int.from_bytes(rng.bytes(16), "little")
        inc = int.from_bytes(rng.bytes(16), "little") | 1
        bg = cls()
        bg.state = {"bit_generator": cls.__name__, "state": {"state": st, "inc": inc},
                    "has_uint32": 0, "uinteger": 0}
        out.append(bg)
    return out


def _generators(cls, seed):
    """Seeded generators plus generators in arbitrary states, including the edge states."""
    gens = [cls(s) for s in range(seed, seed + 20)] + _random_states(cls, 20, seed)
    for st, inc in [(0, 1), (MASK128, 1), (0, MASK128), (MASK128, MASK128), (1 << 127, 3)]:
        bg = cls()
        bg.state = {"bit_generator": cls.__name__, "state": {"state": st, "inc": inc},
                    "has_uint32": 0, "uinteger": 0}
        gens.append(bg)
    return gens


def _same_state(bg, s):
    t, _ = _pcg.state_of(bg)
    return np.array_equal(t, s)


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_random_raw_matches_numpy(cls):
    for bg in _generators(cls, 0):
        s, dxsm = _pcg.state_of(bg)
        assert dxsm == (cls is np.random.PCG64DXSM)
        for n in (1, 2, 7, 1000):
            assert np.array_equal(_pcg.random_raw(s, n, dxsm), bg.random_raw(n))
            assert _same_state(bg, s)


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_random_matches_generator_random(cls):
    for bg in _generators(cls, 100):
        g = np.random.Generator(bg)
        s, dxsm = _pcg.state_of(g)
        assert np.array_equal(_pcg.random(s, 513, dxsm), g.random(513))
        assert _same_state(bg, s)


def _deltas(seed):
    rng = np.random.default_rng(seed)
    small = list(range(0, 70)) + [2**k + d for k in (10, 31, 32, 63, 64, 65, 100, 127)
                                  for d in (-1, 0, 1)]
    big = [int.from_bytes(rng.bytes(16), "little") for _ in range(30)]
    wide = [int(rng.integers(0, 2**62)) for _ in range(30)]
    return small + big + wide + [MASK128, (1 << 128) + 5, (3 << 128) + 12345]


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_advance_matches_numpy(cls):
    for i, bg in enumerate(_generators(cls, 200)):
        for delta in _deltas(i):
            s, dxsm = _pcg.state_of(bg)
            t = _pcg.advance(s, delta, dxsm)
            bg.advance(delta)
            assert _same_state(bg, t), delta
            # the state after advancing reads on as numpy reads on
            assert np.array_equal(_pcg.random_raw(t, 3, dxsm), bg.random_raw(3))


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_advance_equals_drawing(cls):
    for bg in _generators(cls, 300)[:10]:
        s, dxsm = _pcg.state_of(bg)
        for n in (0, 1, 2, 3, 17, 1000):
            t = _pcg.advance(s, n, dxsm)
            _pcg.random_raw(s, n, dxsm)
            assert np.array_equal(s, t)


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_negative_advance_steps_back(cls):
    bg = cls(3)
    s, dxsm = _pcg.state_of(bg)
    first = _pcg.random_raw(s.copy(), 10, dxsm)
    t = _pcg.advance(_pcg.advance(s, 10, dxsm), -10, dxsm)
    assert np.array_equal(t, s)
    assert np.array_equal(_pcg.random_raw(_pcg.advance(s, 4, dxsm), 6, dxsm), first[4:])


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_jumped_matches_numpy(cls):
    for bg in _generators(cls, 400)[:15]:
        s, dxsm = _pcg.state_of(bg)
        for jumps in (1, 2, 3, 10, 2**40 + 1, 2**130 + 7):
            assert _same_state(bg.jumped(jumps), _pcg.jumped(s, jumps, dxsm))


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_jump_coefficients_compose(cls):
    bg = cls(11)
    s, dxsm = _pcg.state_of(bg)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = (int.from_bytes(rng.bytes(16), "little") for _ in range(2))
        assert np.array_equal(_pcg.advance(_pcg.advance(s, a, dxsm), b, dxsm),
                              _pcg.advance(s, a + b, dxsm))
    c = _pcg.jump_coeffs(0, s, dxsm)
    assert list(c) == [0, 1, 0, 0]


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_state_roundtrip_clears_buffer(cls):
    g = np.random.Generator(cls(5))
    g.integers(0, 2**32, dtype=np.uint32)          # fills numpy's 32-bit buffer
    assert g.bit_generator.state["has_uint32"] == 1
    s, _ = _pcg.state_of(g)
    h = np.random.Generator(cls())
    _pcg.set_state(h, s)
    assert h.bit_generator.state["has_uint32"] == 0
    assert _same_state(h.bit_generator, s)
    assert np.array_equal(h.bit_generator.random_raw(4), g.bit_generator.random_raw(4))


def test_rejects_other_bit_generators():
    with pytest.raises(TypeError):
        _pcg.state_of(np.random.MT19937(1))


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_block_states_match_numpy(cls):
    bg = cls(21)
    s, dxsm = _pcg.state_of(bg)
    widths = np.array([16, 16, 8, 3, 1, 16], dtype=np.int64)
    rows = 13
    states = _pcg.block_states(s, widths, rows, dxsm)
    ref = cls()
    ref.state = bg.state
    for i, w in enumerate(widths):
        assert _same_state(ref, states[i])
        ref.advance((rows * int(w) + 1) // 2)
    assert _same_state(ref, states[-1])


# ---------------------------------------------------------------------------------------------
# Founder allele pieces
# ---------------------------------------------------------------------------------------------

SPECS = {
    "uniform": Independent(n=37, afs=("uniform", 0.0, 1.0)),
    "beta": Independent(n=60, afs=("beta", 0.3, 0.3)),
    "islands": Structured.islands(3, 11, 0.2),
    "admixed": Structured.islands(2, 9, 0.2, admixture=np.array([[0.25, 0.75], [1.0, 0.0]])),
    "dirichlet": Structured.islands(3, 7, 0.1, admixture=("dirichlet", 1.0, 2.0, 0.5),
                                    n_admixed=13),
    "all_admixed": Structured.islands(2, 0, 0.2, admixture=("dirichlet", 1.0, 2.0),
                                      n_admixed=20),
}


def _check_pieces(spec, sites, rng_factory, seed):
    genome = GenomeMap.unlinked_sites(sites)
    f = spec.generate(genome, rng_factory(seed), packed=True)
    alleles = f.haplotypes.block(0, sites)
    st = _pcg.founder_stream(spec, sites, rng_factory(seed))
    assert st.n_haplotypes == alleles.shape[0] and st.n_sites == sites
    k, nb = st.n_haplotypes, st.starts.shape[0]
    pick = np.random.default_rng(seed + 1)
    # every piece, then random rows and blocks in any order, with repeats
    cases = [(np.arange(k), np.arange(nb))]
    for _ in range(5):
        cases.append((pick.integers(0, k, pick.integers(1, 2 * k)),
                      pick.integers(0, nb, pick.integers(1, 2 * nb))))
    for rows, blocks in cases:
        got = st.pieces(rows, blocks)
        want = np.concatenate([alleles[rows][:, st.starts[i]:st.starts[i] + st.widths[i]]
                               for i in blocks], axis=1)
        assert np.array_equal(got, want)
    # single pieces in any order, rows beyond one radix table (1024) included when k allows
    n = 3 * k * nb
    rows, blocks = pick.integers(0, k, n), pick.integers(0, nb, n)
    got = st.scattered(rows, blocks)
    pw = st.widths[blocks]
    assert got.shape == (n, pw.max())
    j = np.arange(pw.max())
    padded = np.pad(alleles, ((0, 0), (0, pw.max())))
    want = padded[rows[:, None], st.starts[blocks][:, None] + j]
    want[j >= pw[:, None]] = 0
    assert np.array_equal(got, want)
    return st


@pytest.mark.parametrize("name", sorted(SPECS))
@pytest.mark.parametrize("sites", [8, 203, 4099])
@pytest.mark.parametrize("block_bytes", [None, 8 * 8 * 64, 8 * 8 * 1000])
def test_pieces_equal_full_draw(monkeypatch, name, sites, block_bytes):
    # small block budgets give 8- to 64-site stream blocks, so pieces cross every boundary;
    # 203 sites leave a 3-site last block, so odd rows start on the high half of a draw
    if block_bytes is not None:
        monkeypatch.setattr(base_mod, "_BLOCK_BYTES", block_bytes)
    for seed in (0, 7):
        _check_pieces(SPECS[name], sites, np.random.default_rng, seed)


def test_scattered_rows_across_radix_tables(monkeypatch):
    # 2,400 haplotypes: rows span three 1024-row tables; 8-site blocks
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 2400)
    spec = Independent(n=1200, afs=("uniform", 0.0, 1.0))
    genome = GenomeMap.unlinked_sites(61)
    alleles = spec.generate(genome, np.random.default_rng(3)).haplotypes.block(0, 61)
    st = _pcg.founder_stream(spec, 61, np.random.default_rng(3))
    assert st.widths[0] == 8 and st.widths[-1] == 5
    rows = np.repeat(np.arange(st.n_haplotypes), st.starts.shape[0])
    blocks = np.tile(np.arange(st.starts.shape[0]), st.n_haplotypes)
    got = st.scattered(rows, blocks)
    for i, (a, w) in enumerate(zip(st.starts, st.widths)):
        assert np.array_equal(got[blocks == i, :w], alleles[:, a:a + w])


@pytest.mark.parametrize("cls", BIT_GENERATORS)
def test_pieces_for_both_generators_and_final_state(monkeypatch, cls):
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 64)
    spec = SPECS["dirichlet"]
    st = _check_pieces(spec, 1001, lambda s: np.random.Generator(cls(s)), 5)
    # the layout pass ends where the full draw leaves the allele stream
    _, r_freq, r_alleles = np.random.Generator(cls(5)).spawn(3)
    layout = spec._layout(np.random.Generator(cls(5)).spawn(3)[0])
    base_mod._draw_alleles(r_alleles, spec._leaf_freq(1001, r_freq), 2 * layout.n, 1001,
                           layout.hap_groups(), layout.hap_ancestry(), True)
    assert _same_state(r_alleles.bit_generator, st.states[-1])
