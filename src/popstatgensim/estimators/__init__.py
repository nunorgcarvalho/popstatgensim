"""Estimators: thin wrappers around Falconer, plus native Haseman-Elston regression.

Every estimator returns an :class:`EstimateResult` (PRS-CS returns a :class:`PolygenicScore`,
whose ``evaluate`` does). Falconer is optional and imported only when a wrapper runs. The
registry (:func:`register`, :func:`available`, :func:`get`, :func:`run`) records which records
each estimator consumes, so new estimators plug in without changes to the data layer.
"""

from .greml import GREML_DEFAULTS, GremlSession, greml
from .he import he
from .prscs import PolygenicScore, prscs
from .registry import RECORD_KINDS, Entry, Registry, available, get, register, run
from .result import EstimateResult, versions

register("greml", greml, requires={"y": "phenotype", "grms": "grm"}, dependencies=("falconer",))
register("he", he, requires={"y": "phenotype", "grms": "grm"})
register("prscs", prscs, requires={"sumstats": "sumstats", "ld_blocks": "ld_blocks"},
         dependencies=("falconer",))

__all__ = [
    "EstimateResult",
    "Entry",
    "GREML_DEFAULTS",
    "GremlSession",
    "PolygenicScore",
    "RECORD_KINDS",
    "Registry",
    "available",
    "get",
    "greml",
    "he",
    "prscs",
    "register",
    "run",
    "versions",
]
