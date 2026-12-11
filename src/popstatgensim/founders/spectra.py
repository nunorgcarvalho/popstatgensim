"""Allele frequency spectra of real genotyping arrays, as aggregate histograms (D-0134).

A spectrum is a histogram of minor allele frequencies (MAF) over the polymorphic sites of a
genotyping array: bin edges and the number of sites per bin. Aggregates only, no individual's
data. A founder model uses one through ``afs=("spectrum", name)`` (`founders.base.draw_afs`):
each site's root frequency is drawn by choosing a bin with probability proportional to its
count, a MAF uniform within the bin, and which allele is the minor one with probability 1/2
each (an array's reference and alternative alleles say nothing about which is ancestral).

Spectra shipped (`ALLELE_SPECTRA`, by name; `allele_spectrum` loads one):

* ``"ukb_array"``: the UK Biobank genotyping array (UK BiLEVE and UK Biobank Axiom arrays;
  Bycroft et al. 2018, Nature 562:203-209) as phased by Loh et al., 716,197 autosomal sites,
  all 487,409 people; frequencies by plink2 ``--freq``; derived by
  ``validation/array_spectrum.py`` (provenance in the registry entry).

The realistic founder model (`founders.realistic`) draws its frequencies from ``"ukb_array"``.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

__all__ = ["ALLELE_SPECTRA", "AlleleSpectrum", "allele_spectrum", "spectrum_sha256"]

_DATA = os.path.join(os.path.dirname(__file__), "data")

#: Shipped spectra: name -> file and provenance (aggregates only).
ALLELE_SPECTRA: dict[str, dict] = {
    "ukb_array": {
        "file": "ukb_array_maf.npz",
        "array": ("UK Biobank genotyping array: UK BiLEVE and UK Biobank Axiom arrays "
                  "(Affymetrix), autosomes"),
        "source": ("UK Biobank genotypes (Bycroft C. et al. 2018, The UK Biobank resource with "
                   "deep phenotyping and genomic data, Nature 562:203-209), phased by Loh P.-R. "
                   "(votePhase5_no1000; /n/groups/price/nuno/resources/poru_phased); "
                   "487,409 people, all ancestries, accessed under the lab's UK Biobank "
                   "application"),
        "statistic": ("histogram of minor allele frequencies over the 716,197 autosomal sites; "
                      "monomorphic sites excluded (their share in 'monomorphic_share')"),
        "derivation": ("validation/array_spectrum.py freq: plink2 --freq per chromosome over all "
                       "people, MAF = min(p, 1 - p), counted in fixed bins (fine below 5%)"),
        "n_sites": 716197,
        "monomorphic_share": 4.9e-05,   # 35 of 716,197 sites
        "mean_het": 0.1678,             # mean 2 p (1 - p) over all sites
        "share_maf_below_0.01": 0.158,
        "share_maf_below_0.05": 0.508,
        # sha256 of the float64 little-endian bytes of edges then the int64 bytes of counts
        "sha256": "22977795e619acd0a70d0d7c5efdbc0d68d7902fe0e79fae46bb3ac57f320ade",
    },
}


def spectrum_sha256(edges: np.ndarray, counts: np.ndarray) -> str:
    """sha256 of a spectrum's content (edges as float64, then counts as int64, little-endian)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(edges, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(counts, dtype="<i8").tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class AlleleSpectrum:
    """A binned spectrum of minor allele frequencies.

    Attributes
    ----------
    name : str
    edges : (K + 1,) float64
        Bin edges, increasing, in ``[0, 0.5]``.
    counts : (K,) int64
        Sites per bin.
    provenance : dict
    """

    name: str
    edges: np.ndarray = field(repr=False)
    counts: np.ndarray = field(repr=False)
    provenance: dict = field(repr=False, default_factory=dict)

    def __post_init__(self):
        e = np.asarray(self.edges, dtype=np.float64)
        c = np.asarray(self.counts, dtype=np.int64)
        if e.ndim != 1 or c.ndim != 1 or e.size != c.size + 1 or c.size == 0:
            raise ValueError("a spectrum needs K + 1 edges and K counts")
        if e[0] < 0 or e[-1] > 0.5 or np.any(np.diff(e) <= 0):
            raise ValueError("spectrum edges must increase within [0, 0.5]")
        if np.any(c < 0) or c.sum() == 0:
            raise ValueError("spectrum counts must be >= 0 with a positive total")
        object.__setattr__(self, "edges", e)
        object.__setattr__(self, "counts", c)

    @property
    def probs(self) -> np.ndarray:
        """Share of sites per bin."""
        return self.counts / self.counts.sum()

    @property
    def mean_het(self) -> float:
        """Expected heterozygosity ``E[2 q (1 - q)]`` of the model (uniform within bins)."""
        a, b = self.edges[:-1], self.edges[1:]
        # mean of 2 q (1 - q) for q uniform on [a, b]
        m = (b ** 2 - a ** 2) - 2.0 / 3.0 * (b ** 3 - a ** 3)
        return float(np.sum(self.probs * m / (b - a)))

    def draw(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """``size`` frequencies of allele 1 (float64): a bin by its share, a MAF uniform in the
        bin, then allele 1 the minor one with probability 1/2. Uses ``3 * size`` uniforms."""
        u = rng.random((3, int(size)))
        cum = np.cumsum(self.probs)
        cum[-1] = 1.0
        k = np.minimum(np.searchsorted(cum, u[0], side="right"), cum.size - 1)
        a, b = self.edges[k], self.edges[k + 1]
        q = a + u[1] * (b - a)
        return np.where(u[2] < 0.5, q, 1.0 - q)


@lru_cache(maxsize=None)
def allele_spectrum(name: str) -> AlleleSpectrum:
    """Load a shipped spectrum by name (its content checked against the recorded sha256)."""
    try:
        entry = ALLELE_SPECTRA[name]
    except KeyError:
        raise ValueError(f"unknown allele spectrum {name!r}; shipped: "
                         f"{', '.join(sorted(ALLELE_SPECTRA))}") from None
    with np.load(os.path.join(_DATA, entry["file"]), allow_pickle=False) as z:
        edges, counts = z["edges"], z["counts"]
    got = spectrum_sha256(edges, counts)
    if entry["sha256"] is not None and got != entry["sha256"]:
        raise ValueError(f"allele spectrum {name!r}: content sha256 {got[:12]}... does not match "
                         f"the registry's {entry['sha256'][:12]}...")
    prov = {k: v for k, v in entry.items() if k not in ("file",)}
    return AlleleSpectrum(name=name, edges=edges, counts=counts, provenance=prov)
