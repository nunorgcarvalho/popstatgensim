"""The tiled allele draw is bit-for-bit the block-by-block draw it replaced.

`_FrequencyModel.generate` used to draw one stream block of ``_block_width(2 n)`` sites at a
time with numpy (`_draw_block`) and assemble the blocks with numpy (`_assemble`). It now draws
tiles with a compiled kernel; for the same seed the founders must not change. The oracle is
that older path, kept in ``helpers.founders_reference``.
"""

import numpy as np
import pytest
from helpers.founders_reference import assemble_reference, frequency_model_reference

from popstatgensim.founders import Copying, Independent, Structured
from popstatgensim.founders import base as base_mod
from popstatgensim.founders import copying as copying_mod
from popstatgensim.founders import kernels
from popstatgensim.genome import GenomeMap

SPECS = {
    "uniform": Independent(n=37, afs=("uniform", 0.0, 1.0)),
    "beta": Independent(n=60, afs=("beta", 0.3, 0.3)),
    "neutral": Independent(n=25, afs=("neutral", 0.01)),
    "islands": Structured.islands(3, 11, 0.2),
    "grid": Structured.grid(2, 3, 4, [0.05, 0.02]),
    "admixed": Structured.islands(2, 9, 0.2, admixture=np.array([[0.25, 0.75], [1.0, 0.0]])),
    "dirichlet": Structured.islands(3, 7, 0.1, admixture=("dirichlet", 1.0, 2.0, 0.5),
                                    n_admixed=13),
    "all_admixed": Structured.islands(2, 0, 0.2, admixture=("dirichlet", 1.0, 2.0),
                                      n_admixed=20),
}


def _small_tiles(monkeypatch, block_bytes=None, tile_sites=None, slab_draws=None):
    """Shrink the block and tile sizes so small founder sets cross every boundary."""
    if block_bytes is not None:
        monkeypatch.setattr(base_mod, "_BLOCK_BYTES", block_bytes)
    if tile_sites is not None:
        monkeypatch.setattr(base_mod, "_TILE_SITES", tile_sites)
    if slab_draws is not None:
        monkeypatch.setattr(base_mod, "_SLAB_DRAWS", slab_draws)


def _assert_same(f, g):
    assert f.haplotypes.packed == g.haplotypes.packed
    m = f.n_sites
    assert np.array_equal(f.haplotypes.block(0, m), g.haplotypes.block(0, m))
    if f.haplotypes.packed:                       # padding bits too
        assert np.array_equal(f.haplotypes._bits, g.haplotypes._bits)
    assert np.allclose(f.freq, g.freq, rtol=1e-12, atol=1e-15)     # latent p0 (D-0099)
    assert np.array_equal(f.realized_freq(), g.realized_freq())
    assert np.array_equal(f.deme, g.deme) and f.deme_names == g.deme_names
    assert f.attrs.keys() == g.attrs.keys()
    for key in f.attrs:
        assert np.array_equal(f.attrs[key], g.attrs[key])


@pytest.mark.parametrize("name", sorted(SPECS))
@pytest.mark.parametrize("packed", [None, True, False])
def test_default_sizes_match_block_draw(name, packed):
    spec = SPECS[name]
    for seed in (0, 7):
        genome = GenomeMap.unlinked_sites(4099)            # two frequency chunks, odd tail
        f = spec.generate(genome, np.random.default_rng(seed), packed=packed)
        ref, _ = frequency_model_reference(spec, genome, np.random.default_rng(seed), packed)
        _assert_same(f, ref)


@pytest.mark.parametrize("name", sorted(SPECS))
@pytest.mark.parametrize("sites", [8, 13, 203, 8197])
def test_many_blocks_tiles_and_slabs_match_block_draw(monkeypatch, name, sites):
    # 8- to 64-site stream blocks, 2 to 8 blocks per tile, slabs of a few rows: every block,
    # tile, slab and chunk boundary is crossed, and the last block is partial
    spec = SPECS[name]
    for block_bytes, tile_sites, slab_draws in [(8 * 8 * 64, 64, 64), (8 * 8 * 100, 32, 300),
                                                (8 * 8 * 1000, 7, 8)]:
        _small_tiles(monkeypatch, block_bytes, tile_sites, slab_draws)
        genome = GenomeMap.unlinked_sites(sites)
        for seed, packed in [(1, True), (2, False)]:
            f = spec.generate(genome, np.random.default_rng(seed), packed=packed)
            ref, _ = frequency_model_reference(spec, genome, np.random.default_rng(seed), packed)
            _assert_same(f, ref)


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.PCG64DXSM,
                                           np.random.MT19937, np.random.Philox,
                                           np.random.SFC64])
def test_every_bit_generator_matches_block_draw(monkeypatch, bit_generator):
    # PCG64 and PCG64DXSM jump between stream blocks; the others draw one block at a time
    _small_tiles(monkeypatch, 8 * 8 * 64, 64, 100)
    spec = SPECS["dirichlet"]
    genome = GenomeMap.unlinked_sites(1001)
    f = spec.generate(genome, np.random.Generator(bit_generator(5)), packed=True)
    ref, _ = frequency_model_reference(spec, genome, np.random.Generator(bit_generator(5)), True)
    _assert_same(f, ref)


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.MT19937])
def test_stream_is_consumed_exactly(monkeypatch, bit_generator):
    # the allele stream ends where the block draw left it, so later draws are unchanged too
    _small_tiles(monkeypatch, 8 * 8 * 50, 64, 100)
    spec = SPECS["admixed"]
    layout = spec._layout(np.random.default_rng(0))
    k, m = 2 * layout.n, 777
    p = np.random.default_rng(1).uniform(0, 1, (layout.n_leaves, m))
    a, b = np.random.Generator(bit_generator(9)), np.random.Generator(bit_generator(9))
    w = base_mod._block_width(k)
    haps, freq = base_mod._draw_alleles(a, [p], k, m, layout.hap_groups(),
                                        layout.hap_ancestry(), True)
    blocks = ((s, base_mod._draw_block(b, q, k, layout.hap_groups(), layout.hap_ancestry()))
              for s, q in base_mod._freq_blocks([p], w))
    ref_haps, ref_freq = assemble_reference(k, m, True, blocks)
    assert np.array_equal(haps._bits, ref_haps._bits) and np.array_equal(freq, ref_freq)
    assert np.array_equal(a.bit_generator.random_raw(5), b.bit_generator.random_raw(5))


def test_copying_assembly_matches_numpy(monkeypatch):
    spec = Copying(base=Structured.islands(2, 30, 0.1, admixture=np.array([[0.5, 0.5]])),
                   panel_size=6, rate_variation=0.5)
    genome = GenomeMap.uniform(1003, n_chrom=2)
    for packed in (True, False):
        f = spec.generate(genome, np.random.default_rng(4), packed=packed)
        monkeypatch.setattr(copying_mod, "_assemble", assemble_reference)
        g = spec.generate(genome, np.random.default_rng(4), packed=packed)
        monkeypatch.undo()
        _assert_same(f, g)
        assert np.array_equal(f.site_attrs["switch_rate"], g.site_attrs["switch_rate"])


@pytest.mark.parametrize("w", [1, 7, 8, 9, 16, 23])
def test_pack_bits_kernel(w):
    rng = np.random.default_rng(w)
    k, m, a = 11, 40, 8
    blk = rng.integers(0, 2, (k, w), dtype=np.uint8)
    for packed in (True, False):
        out = (np.zeros((k, (m + 7) // 8), np.uint8) if packed
               else np.zeros((k, m), np.uint8))
        counts = np.zeros(m, np.int64)
        kernels.pack_bits(blk, a, out, counts, packed)
        full = np.zeros((k, m), np.uint8)
        full[:, a:a + w] = blk
        assert np.array_equal(out, np.packbits(full, axis=1) if packed else full)
        assert np.array_equal(counts, full.sum(axis=0))


def test_draw_bits_kernel():
    # allele 1 exactly when u < threshold or full; segments carry their own row-major uniforms
    rng = np.random.default_rng(0)
    k, a, widths = 6, 16, np.array([8, 16, 5], dtype=np.int64)
    w = int(widths.sum())
    useg = [rng.integers(0, 2**32, k * wi, dtype=np.uint64).astype(np.uint32) for wi in widths]
    useg[0][:8] = 2**32 - 1
    u = np.concatenate(useg)
    off = np.concatenate([[0], np.cumsum(k * widths)[:-1]]).astype(np.int64)
    thr = rng.integers(0, 2**32, (2, w), dtype=np.uint64).astype(np.uint32)
    full = (rng.random((2, w)) < 0.1).astype(np.uint8)
    full[0, :3], thr[1, :3] = 1, 0
    row_thr = np.array([0, 1, 1, 0, 1, 0], dtype=np.int64)
    grid = np.concatenate([x.reshape(k, -1) for x in useg], axis=1)
    alleles = ((grid < thr[row_thr]) | (full[row_thr] == 1)).astype(np.uint8)
    for packed in (True, False):
        m = a + w + 3
        out = np.zeros((k, (m + 7) // 8) if packed else (k, m), np.uint8)
        counts = np.zeros(m, np.int64)
        kernels.draw_bits(u, off, widths, 0, k, a, row_thr, thr, full, out, counts, packed)
        expect = np.zeros((k, m), np.uint8)
        expect[:, a:a + w] = alleles
        assert np.array_equal(out, np.packbits(expect, axis=1) if packed else expect)
        assert np.array_equal(counts, expect.sum(axis=0))
    assert np.all(expect[row_thr == 0, a:a + 3] == 1)
    assert np.all(expect[row_thr == 1, a:a + 3] == full[1, :3])     # threshold 0: only if full
