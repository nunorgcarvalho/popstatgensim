"""Genome layer: maps, founder haplotypes, transmission records, mosaics and genome stores.

The simulator stores founder haplotypes once and one transmission record per meiosis; mosaics
(founder-segment lists) are derived from the records, and genotypes are decoded from mosaics
and founder alleles on demand. De novo mutations (`Mutations`, opt-in) flip transmitted alleles.
See docs/architecture/beta_design.md, sections 2, 4.2-4.6 and 4.9.
"""

from . import ibd
from .founders import FounderHaplotypes
from .ibd import IBDSegments, IBDSharing
from .map import GenomeMap, recombination_fraction
from .mosaic import Mosaic, compose
from .mutation import Mutations, draw_mutations
from .store import DenseStore, GenomeStore, GenotypeReader, MosaicStore, decode_mosaic, make_store
from .transmission import (
    Transmission,
    UnlinkedTransmission,
    draw_transmission,
    draw_unlinked_transmission,
)

__all__ = [
    "GenomeMap",
    "recombination_fraction",
    "FounderHaplotypes",
    "Transmission",
    "UnlinkedTransmission",
    "draw_transmission",
    "draw_unlinked_transmission",
    "Mosaic",
    "compose",
    "Mutations",
    "draw_mutations",
    "GenomeStore",
    "GenotypeReader",
    "MosaicStore",
    "DenseStore",
    "make_store",
    "decode_mosaic",
    "ibd",
    "IBDSegments",
    "IBDSharing",
]
