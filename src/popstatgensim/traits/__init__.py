"""Trait architectures, their evaluation and the stored values (design section 7).

- :mod:`.architecture`: :class:`Architecture` (the spec), :class:`Trait`, links, ``correlate``;
- :mod:`.components`: the component kinds, one module per family;
- :mod:`.effects`: effect-size sampling and calibration;
- :mod:`.engine`: :class:`RealizedArchitecture`, :class:`TraitContext`, evaluation;
- :mod:`.truth`: :class:`Truth`, the true variance decomposition of a set of individuals;
- :mod:`.values`: :class:`TraitValues`, per-individual values over all generations.
"""

from .architecture import Architecture, Correlation, Link, Threshold, Trait
from .components import (
    Additive,
    Causal,
    Component,
    Covariate,
    Dominance,
    Field,
    GeneticComponent,
    Group,
    Interaction,
    Noise,
    ParentalGenetic,
    Transmission,
)
from .engine import RealizedArchitecture, TraitContext, realize
from .truth import Truth, truth
from .values import TraitValues

__all__ = [
    "Architecture",
    "Trait",
    "Correlation",
    "Link",
    "Threshold",
    "Component",
    "GeneticComponent",
    "Additive",
    "Dominance",
    "ParentalGenetic",
    "Transmission",
    "Causal",
    "Covariate",
    "Interaction",
    "Group",
    "Field",
    "Noise",
    "RealizedArchitecture",
    "TraitContext",
    "realize",
    "Truth",
    "truth",
    "TraitValues",
]
