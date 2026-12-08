"""Estimators: thin wrappers around Falconer (GREML, Haseman-Elston, RDR, LDSC, PRS-CS), plus the
native even/odd-chromosome PGS correlation.

Every estimator returns an :class:`EstimateResult` (PRS-CS returns a :class:`PolygenicScore`,
whose ``evaluate`` does). Falconer is optional and imported only when a wrapper runs. The
registry (:func:`register`, :func:`available`, :func:`get`, :func:`run`) records which records
each estimator consumes, so new estimators plug in without changes to the data layer.
"""

from ..cohort.gwas import gwas
from .eo_am import eo_am
from .greml import GREML_DEFAULTS, GremlSession, greml
from .he import he
from .ldsc import ld_scores, ldsc_h2, ldsc_rg
from .prscs import PolygenicScore, prscs
from .rdr import rdr
from .registry import RECORD_KINDS, Entry, Registry, available, get, register, run
from .result import Estimate, EstimateResult, estimate_name, versions

register("greml", greml, requires={"y": "phenotype", "grms": "grm"}, dependencies=("falconer",))
register("he", he, requires={"y": "phenotype", "grms": "grm"}, dependencies=("falconer",))
register("rdr", rdr, requires={"y": "phenotype", "grms": "grm"}, dependencies=("falconer",),
         description="RDR (REML or HE) with the PC variance returned to the non-direct total")
register("eo_am", eo_am, requires={"genotypes": "genotypes"},
         description="Even/odd-chromosome PGS correlation (assortative mating); also takes weights=")
register("gwas", gwas, requires={"view": "genotypes", "y": "phenotype"}, dependencies=("falconer",),
         description="Per-site association (population, sib-difference or trio), Falconer's kernel by default")
register("ld_scores", ld_scores, requires={"genotypes": "genotypes"},
         description="LD Scores of a reference panel in exact cM windows (Falconer or native numpy)")
register("ldsc_h2", ldsc_h2, requires={"sumstats": "sumstats", "ld": "ld_scores"}, dependencies=("falconer",))
register("ldsc_rg", ldsc_rg, requires={"sumstats_1": "sumstats", "sumstats_2": "sumstats", "ld": "ld_scores"},
         dependencies=("falconer",))
register("prscs", prscs, requires={"sumstats": "sumstats", "ld_blocks": "ld_blocks"},
         dependencies=("falconer",))

__all__ = [
    "Estimate",
    "EstimateResult",
    "Entry",
    "GREML_DEFAULTS",
    "GremlSession",
    "PolygenicScore",
    "RECORD_KINDS",
    "Registry",
    "available",
    "eo_am",
    "estimate_name",
    "get",
    "greml",
    "he",
    "ld_scores",
    "ldsc_h2",
    "ldsc_rg",
    "prscs",
    "rdr",
    "register",
    "run",
    "versions",
]
