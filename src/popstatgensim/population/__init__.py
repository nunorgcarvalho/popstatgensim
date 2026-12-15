"""Individuals, unions, pedigree, relative pairs and population structure."""

from . import ages, mate_history, outcomes, relations, relatives
from .ages import BirthYearModel, BirthYears, age_gap_stats, assign_birth_years
from .individuals import Individuals, Unions
from .mate_history import MatePairHistory
from .pedigree import Pedigree, Relationship
from .size import SizeTrajectory
from .structure import Structure

__all__ = ["BirthYearModel", "BirthYears", "assign_birth_years", "age_gap_stats", "ages",
           "Individuals", "Unions", "MatePairHistory", "mate_history", "outcomes", "Pedigree",
           "Relationship", "SizeTrajectory", "Structure", "relatives", "relations"]
