"""The eager founder draw run in threads equals the serial draw: alleles, frequencies and the
state the generator is left in."""

import numpy as np
import pytest

from popstatgensim.founders import Independent, Structured
from popstatgensim.founders import base as base_mod
from popstatgensim.genome import GenomeMap

SPECS = {
    "uniform": Independent(n=37, afs=("uniform", 0.0, 1.0)),
    "beta": Independent(n=60, afs=("beta", 0.3, 0.3)),
    "islands": Structured.islands(3, 11, 0.2),
    "dirichlet": Structured.islands(3, 7, 0.1, admixture=("dirichlet", 1.0, 2.0, 0.5),
                                    n_admixed=13),
}


def _draw(spec, sites, seed, cls, threads, monkeypatch, packed):
    monkeypatch.setattr(base_mod, "_draw_threads", lambda: threads)
    monkeypatch.setattr(base_mod, "_TILE_SITES", 64)      # many tiles at test sizes
    rng = np.random.Generator(cls(seed))
    f = spec.generate(GenomeMap.unlinked_sites(sites), rng, packed=packed)
    return f, rng.bit_generator.state, rng.random(3)


@pytest.mark.parametrize("name", sorted(SPECS))
@pytest.mark.parametrize("sites", [8, 203, 4099])
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("cls", [np.random.PCG64, np.random.PCG64DXSM])
@pytest.mark.parametrize("packed", [True, False])
def test_threads_equal_serial(monkeypatch, name, sites, seed, cls, packed):
    a, sa, ra = _draw(SPECS[name], sites, seed, cls, 1, monkeypatch, packed)
    b, sb, rb = _draw(SPECS[name], sites, seed, cls, 4, monkeypatch, packed)
    assert np.array_equal(a.haplotypes.block(0, sites), b.haplotypes.block(0, sites))
    assert np.array_equal(a.freq, b.freq)
    assert np.array_equal(a.haplotypes.allele_freq(), b.haplotypes.allele_freq())
    assert sa == sb and np.array_equal(ra, rb)


def test_non_jumping_generator_stays_serial(monkeypatch):
    a, sa, _ = _draw(SPECS["beta"], 203, 1, np.random.MT19937, 1, monkeypatch, True)
    b, sb, _ = _draw(SPECS["beta"], 203, 1, np.random.MT19937, 4, monkeypatch, True)
    assert np.array_equal(a.haplotypes.block(0, 203), b.haplotypes.block(0, 203))
    assert np.array_equal(sa["state"]["key"], sb["state"]["key"])
