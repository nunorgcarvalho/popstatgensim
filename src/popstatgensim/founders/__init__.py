"""Founder generators (design section 6.1).

A generator is a spec (`FounderSpec`) whose ``generate(map, rng)`` returns `Founders`:

- `Independent`: sites in linkage equilibrium, one deme;
- `Structured`: a Balding-Nichols tree of groups, with `Structured.islands`, `Structured.grid`
  (a quadtree over a grid of demes, numbered like ``population.Structure.grid``) and admixed
  founders;
- `Copying`: linkage disequilibrium by copying a small panel per deme, with regional variation
  of the switch rate (`Copying.for_targets` picks the parameters for a target LD Score);
- `FromArrays`: given haplotypes;
- `Coalescent`: a neutral coalescent history (msprime) as the long time scale, and
  `TreeSequence`: tree sequences made elsewhere; both supply their own map (`FounderSpec.make`)
  and are read from the tree sequences on demand (`founders.treeseq`, `founders.sites`); the
  package's named histories (``uk_fitted@1``), the run-in time offset and the DTWF window rule
  are in `founders.histories`;
- `regional` and `source`: structured founders by region (a region map, founder counts and
  placement on cells, a minimal regional coalescent history `RegionalHistory`) and the pluggable
  founder layer (`FounderSource`: `MsprimeFounders`, the `ShortcutFounders` slot), D-0198-D-0204;
- `realistic`: `Copying` over a frequency model with a real array's spectrum
  (``afs=("spectrum", name)``, `spectra`) and the panel and switch rate of `REALISTIC` (D-0134).

Generation streams over blocks of sites into (bit-packed when large) storage. `FounderSpec.make`
is the entry point a population uses: it returns the map with the founders.
"""

from .base import Founders, FounderSpec
from .copying import Copying, expected_ld_score, expected_r2
from .coalescent import (AmplifiedCoalescent, AmplifiedHaplotypes, Coalescent, TreeSequence,
                         amplify_coalescent)
from .external import FromArrays
from ._realistic import REALISTIC, realistic
from .spectra import ALLELE_SPECTRA, AlleleSpectrum, allele_spectrum
from .structured import Independent, Node, Structured
from .regional import (RegionalHistory, RegionMap, check_panmictic_runin, founder_counts,
                       place_founders, region_deme_map, region_weights)
from .source import FounderDraw, FounderSource, MsprimeFounders, ShortcutFounders

__all__ = [
    "Founders",
    "FounderSpec",
    "Independent",
    "Node",
    "Structured",
    "Copying",
    "FromArrays",
    "Coalescent",
    "TreeSequence",
    "AmplifiedCoalescent",
    "AmplifiedHaplotypes",
    "amplify_coalescent",
    "expected_r2",
    "expected_ld_score",
    "realistic",
    "REALISTIC",
    "ALLELE_SPECTRA",
    "AlleleSpectrum",
    "allele_spectrum",
    "RegionMap",
    "RegionalHistory",
    "region_weights",
    "founder_counts",
    "region_deme_map",
    "place_founders",
    "check_panmictic_runin",
    "FounderSource",
    "FounderDraw",
    "MsprimeFounders",
    "ShortcutFounders",
]
