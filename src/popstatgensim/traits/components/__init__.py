"""Trait components, one module per family (design section 7.1).

- :mod:`.genetic`: ``Additive``, ``Dominance``, ``ParentalGenetic`` (effect sizes on causal sites);
- :mod:`.relational`: ``Transmission``, ``Causal``, ``Covariate``, ``Interaction`` (functions of
  values already in the population);
- :mod:`.environmental`: ``Group``, ``Field``, ``Noise`` (random environment).

Each component is a :class:`~popstatgensim.core.Spec` whose ``evaluate`` method is its formula.
"""

from .base import READS, ROLES, Component, Tags, VarComponent, parse_ref
from .environmental import FAMILY_GROUPS, Field, Group, Noise
from .genetic import Additive, Dominance, GeneticComponent, ParentalGenetic
from .relational import Causal, Covariate, Interaction, Transmission

__all__ = [
    "Component",
    "VarComponent",
    "Tags",
    "READS",
    "ROLES",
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
    "FAMILY_GROUPS",
    "parse_ref",
]
