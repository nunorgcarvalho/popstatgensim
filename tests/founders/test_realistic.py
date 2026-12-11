"""Realistic founders (D-0134): the shipped array spectrum, the ``("spectrum", name)`` afs and
`founders.realistic`."""

import numpy as np
import pytest

from popstatgensim.founders import (REALISTIC, AlleleSpectrum, Copying, Independent, Structured,
                                    allele_spectrum, realistic)
from popstatgensim.founders.base import check_afs
from popstatgensim.founders.spectra import ALLELE_SPECTRA, spectrum_sha256
from popstatgensim.genome import GenomeMap


def test_ukb_array_spectrum_is_shipped_with_its_provenance():
    s = allele_spectrum("ukb_array")
    assert s.counts.sum() == ALLELE_SPECTRA["ukb_array"]["n_sites"] - 35    # polymorphic sites
    assert spectrum_sha256(s.edges, s.counts) == ALLELE_SPECTRA["ukb_array"]["sha256"]
    assert s.edges[0] == 0.0 and s.edges[-1] == 0.5
    # the binned model's heterozygosity is the array's (0.1678) to within the binning
    assert abs(s.mean_het - 0.1678) < 0.002
    assert "Bycroft" in s.provenance["source"]


def test_spectrum_draws_follow_the_bins():
    s = allele_spectrum("ukb_array")
    p = s.draw(400_000, np.random.default_rng(0))
    q = np.minimum(p, 1 - p)
    got = np.histogram(q, s.edges)[0] / q.size
    assert np.abs(got - s.probs).max() < 0.003
    assert abs(np.mean(p > 0.5) - 0.5) < 0.01                 # either allele minor
    assert abs(np.mean(2 * p * (1 - p)) - s.mean_het) < 0.001


def test_spectrum_afs_and_bad_names():
    check_afs(("spectrum", "ukb_array"))
    with pytest.raises(ValueError):
        check_afs(("spectrum", "no_such_array"))
    with pytest.raises(ValueError):
        AlleleSpectrum("x", np.array([0.0, 0.6]), np.array([1]))
    f = Independent(n=50, afs=("spectrum", "ukb_array"))
    out = f.generate(GenomeMap.uniform(500), np.random.default_rng(1))
    assert np.array_equal(out.freq, f.root_freq(500, np.random.default_rng(1)))


def test_realistic_is_copying_over_the_spectrum():
    c = realistic(100)
    assert isinstance(c, Copying) and c.panel_size == REALISTIC["panel_size"]
    assert c.switches_per_morgan == REALISTIC["switches_per_morgan"]
    assert c.overlay_maf == "auto" and c.overlay_cut == 1 / 26
    assert c.base == Independent(n=100, afs=("spectrum", "ukb_array"))
    s = realistic(Structured.islands(2, 10, 0.05))
    assert s.base.afs == ("spectrum", "ukb_array") and isinstance(s.base, Structured)
    with pytest.raises(ValueError):
        realistic(Copying(base=Independent(n=4)))


def test_realistic_parameters_are_pinned():
    # changing these changes every profile with founders: realistic; bump the families'
    # behavior versions (profiles) when doing so
    assert REALISTIC == {"spectrum": "ukb_array", "panel_size": 13, "switches_per_morgan": 417.0,
                         "overlay_maf": "auto"}


@pytest.mark.slow
def test_realistic_founders_heterozygosity_and_short_range_ld():
    """With the overlay (D-0135): founder heterozygosity about 0.156 (the spectrum's, times
    (1 - 1/P) at copied sites) and about 89% of sites polymorphic; r^2 of close copied sites
    about 1/(P - 1) (the array's 0.082 below 0.002 cM)."""
    from helpers.founders_reference import r2_at_lag

    m = GenomeMap.uniform(20_000, n_chrom=1, morgans=0.2)     # 0.001 cM apart
    f = realistic(2000).generate(m, np.random.default_rng(3))
    h = f.haplotypes.block(0, m.n_sites)
    p = h.mean(axis=0)
    P = REALISTIC["panel_size"]
    het = np.mean(2 * p * (1 - p))
    assert abs(het - 0.156) < 0.008
    copied = np.minimum(f.freq, 1 - f.freq) >= 1 / (2 * P)
    q, K = f.freq, h.shape[0]
    want = np.where(copied, 1 - q ** P - (1 - q) ** P, 1 - q ** K - (1 - q) ** K)
    assert abs(np.mean((p > 0) & (p < 1)) - want.mean()) < 0.02     # ~0.85 at 4,000 haplotypes
    r2, idx = r2_at_lag(h, 1)
    sel = copied[idx] & copied[idx + 1]
    assert abs(r2[sel].mean() * (P - 1) - np.exp(-2 * 417.0 * 1e-5)) < 0.1
