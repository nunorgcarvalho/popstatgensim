"""Cohorts and analysis records.

The plain records of section 10 of the design (``GRM``, ``SumStats``, ``LDScores``,
``LDBlocks``) and their alignment helper; the streaming genotype view (``GenotypeView``) and the
analysis functions that produce the records (``grm``, ``gwas``, ``ld_scores``, ``ld_blocks``,
``pca``, ``rdr_grms``, ``dgrm``); measured quantities next to the assortative-mating theory
(``compare_to_theory``, ``compare_trajectory``; module ``measure``; the measurements themselves
are `popstatgensim.quantities`); parental-genotype imputation (``impute_parental``); and
``Cohort``, the sampled individuals of a population, which forwards to all of them
(``pop.cohort(...)``). How a cohort is drawn is written in the stage language of module ``ascertainment``
(``Ascertainment``: stages with at-risk filters, propensities and draws; ``ascertain`` runs one);
``SamplingDesign`` is its compact form for recruitment by birth year and family enrichment, and
``sample_cohort`` draws either; and a UK Biobank-like cohort is one call (``ukb_like_cohort``; its family
structure, beside UK Biobank's, from ``family_structure``); module ``relatedness`` gives the
relatedness evidence of a cohort (exact IBD segments, KING statistics) and the true
relationships.
"""

from .cohort import Cohort
from .genotypes import GenotypeView
from .grm import dgrm, grm, rdr_grms
from .partition import GRMPartition, grm_partition
from .gwas import TrioSumStats, gwas
from .impute import ParentalImputation, impute_parental, matrix_error
from .ld import ld_blocks, ld_scores
from .measure import TheoryComparison, TrajectoryComparison, compare_to_theory, compare_trajectory
from .pca import PCAResult, pca
from . import relatedness
from . import ascertainment
from .ascertainment_record import AscertainmentRecord
from .ascertainment import Ascertainment, AscertainmentResult, AtRisk, Stage, ascertain
from .sampling import DESIGNS, SampledCohort, SamplingDesign, as_ascertainment, sample_cohort
from .family_structure import FamilyStructure, family_structure
from .ukb_like import ukb_like_cohort, ukb_like_population
from .records import GRM, LDBlocks, LDScores, SumStats, intersect, load, site_names

__all__ = ["Cohort", "rdr_grms", "grm_partition", "GRMPartition", "GRM", "LDBlocks", "LDScores", "SumStats", "intersect", "load", "site_names",
           "GenotypeView", "grm", "gwas", "TrioSumStats", "ld_scores", "ld_blocks", "pca",
           "PCAResult", "dgrm", "ParentalImputation", "impute_parental", "matrix_error",
           "TheoryComparison", "TrajectoryComparison", "compare_to_theory", "compare_trajectory",
           "SamplingDesign", "SampledCohort", "sample_cohort", "DESIGNS", "relatedness",
           "ascertainment", "Ascertainment", "AscertainmentResult", "AtRisk", "Stage",
           "ascertain", "as_ascertainment", "AscertainmentRecord",
           "FamilyStructure", "family_structure", "ukb_like_cohort", "ukb_like_population"]
