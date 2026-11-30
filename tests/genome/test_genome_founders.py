"""FounderHaplotypes: packed and unpacked storage agree (design section 4.3)."""

import numpy as np
import pytest

from popstatgensim.genome import FounderHaplotypes
from popstatgensim.genome import founders as founders_mod


@pytest.fixture
def alleles():
    return np.random.default_rng(0).integers(0, 2, size=(12, 61), dtype=np.uint8)


def test_packed_and_unpacked_agree(alleles):
    u = FounderHaplotypes(alleles, packed=False)
    p = FounderHaplotypes(alleles, packed=True)
    assert not u.packed and p.packed
    assert u.n_haplotypes == p.n_haplotypes == 12 and u.n_sites == p.n_sites == 61
    for start, stop in [(0, 61), (0, 8), (3, 3), (5, 13), (8, 16), (17, 61), (60, 61)]:
        a, b = u.block(start, stop), p.block(start, stop)
        assert a.dtype == b.dtype == np.uint8
        assert np.array_equal(a, alleles[:, start:stop])
        assert np.array_equal(b, alleles[:, start:stop])
    rows = np.array([11, 0, 5, 5])
    assert np.array_equal(p.block(9, 30, rows=rows), alleles[rows, 9:30])
    assert np.array_equal(u.block(9, 30, rows=rows), alleles[rows, 9:30])
    sites = np.array([0, 1, 7, 8, 9, 33, 60, 60])
    assert np.array_equal(u.take(sites), alleles[:, sites])
    assert np.array_equal(p.take(sites), alleles[:, sites])
    assert np.array_equal(p.take(sites, rows=rows), alleles[np.ix_(rows, sites)])
    assert np.array_equal(u.take(sites, rows=rows), alleles[np.ix_(rows, sites)])
    assert np.allclose(u.allele_freq(), alleles.mean(axis=0))
    assert np.array_equal(u.allele_freq(), p.allele_freq())


def test_packed_allele_freq_in_chunks(alleles, monkeypatch):
    monkeypatch.setattr(founders_mod, "_CHUNK_BYTES", 100)
    p = FounderHaplotypes(alleles, packed=True)
    assert np.allclose(p.allele_freq(), alleles.mean(axis=0))


def test_from_packed_masks_padding(alleles):
    bits = np.packbits(alleles, axis=1)
    bits[:, -1] |= 0x07                         # garbage in the padding bits
    p = FounderHaplotypes.from_packed(bits, 61)
    assert p.packed and np.array_equal(p.block(0, 61), alleles)
    assert np.allclose(p.allele_freq(), alleles.mean(axis=0))
    with pytest.raises(ValueError):
        FounderHaplotypes.from_packed(bits, 70)


def test_from_packed_without_copy_takes_ownership(alleles):
    bits = np.packbits(alleles, axis=1)
    bits[:, -1] |= 0x07                         # garbage in the padding bits
    p = FounderHaplotypes.from_packed(bits, 61, copy=False)
    assert np.shares_memory(p._bits, bits)
    assert not bits.flags.writeable             # ownership: the caller's array is now read-only
    assert np.all(bits[:, -1] & 0x07 == 0)      # padding cleared in place
    assert np.array_equal(p.block(0, 61), alleles)
    assert np.allclose(p.allele_freq(), alleles.mean(axis=0))
    fresh = np.packbits(alleles, axis=1)
    for bad in (fresh[:, ::-1], np.asfortranarray(fresh), bits, fresh.tolist()):
        with pytest.raises(ValueError, match="copy=False"):
            FounderHaplotypes.from_packed(bad, 61, copy=False)


def test_default_packing_threshold(monkeypatch, alleles):
    assert not FounderHaplotypes(alleles).packed
    monkeypatch.setattr(founders_mod, "PACK_THRESHOLD", alleles.size - 1)
    assert FounderHaplotypes(alleles).packed


def test_copy_and_readonly(alleles):
    src = alleles.copy()
    u = FounderHaplotypes(src, packed=False)
    src[:] = 0
    assert np.array_equal(u.block(0, 61), alleles)
    with pytest.raises(ValueError):
        u.block(0, 61)[0, 0] = 1


def test_validation():
    with pytest.raises(ValueError):
        FounderHaplotypes(np.array([[0, 2]]))
    with pytest.raises(ValueError):
        FounderHaplotypes(np.zeros(5, dtype=np.uint8))
    with pytest.raises(TypeError):
        FounderHaplotypes(np.zeros((2, 2)))
    f = FounderHaplotypes(np.zeros((2, 3), dtype=bool))
    with pytest.raises(IndexError):
        f.block(2, 4)
    with pytest.raises(IndexError):
        f.take(np.array([3]))
