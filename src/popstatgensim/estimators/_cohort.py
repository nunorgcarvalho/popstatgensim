"""Estimators on a cohort: relationship matrices from the cohort, truth from the simulator.

`greml(cohort, trait, components=...)` (and `he` the same way) builds the relationship
matrices named by ``components`` from a `Cohort`, reads the phenotype, and attaches the
simulator's true values of the parameters whose true value is unambiguous.

Components
----------
``"snp"``       genomic GRM of the cohort's genotypes (`Cohort.grm`), label ``snp``
``"ibd"``       twice the exact realized kinship since the founders (`Cohort.ibd_kinship`),
                label ``ibd`` (needs a mosaic store)
``"pedigree"``  twice the expected pedigree kinship (`Cohort.pedigree_kinship`), label
                ``pedigree``, tracing ``depth`` generations of ancestry above the cohort's
                earliest generation (default 3, enough for every relationship of kinship
                >= 1/64: second cousins share great-grandparents). Ancestors further up are
                treated as unrelated founders, so relatedness through them counts as zero and
                the matrix stays sparse in deep pedigrees.
``"rdr"``       the three relatedness-disequilibrium matrices (`cohort.grm.rdr_grms`), labels
                ``o`` (offspring), ``p`` (parental) and ``op`` (cross); uses the members whose
                parents have genotypes, and every other matrix is then built on them too

Truth
-----
Filled from the cohort's `Truth` (variances with ``ddof=0`` over the individuals used), only for
a trait without a link (on a liability scale the observed-scale target is ambiguous):

- one of ``snp`` / ``ibd`` / ``pedigree`` alone: ``var[<label>] = Var(A_total)`` and
  ``h2[<label>] = h2 = Var(A_total) / Var(y)``, the additive variance of the individuals' own
  genotypes, whatever else the trait has (indirect effects, structure-linked environment): the
  gap between estimate and truth is then the bias being studied;
- several of them: only ``h2``, the total genetic share;
- ``rdr`` alone: ``var[o] = Var(A_total)``, and, when every parental effect of the trait is a
  ``ParentalGenetic`` on both parents (no ``Transmission``), ``var[p] = Var(P)`` and
  ``var[op] = 2 Cov(A_total, P)`` with ``P`` the sum of the trait's ``ParentalGenetic``
  components (0 when there are none), each also as ``h2[<label>]`` (over ``Var(y)``).

``var_e`` is never filled: what the residual absorbs depends on the components fitted.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.errors import MissingDataError
from .result import estimate_name

__all__ = ["COMPONENTS", "DEFAULT_DEPTH", "is_cohort", "cohort_inputs", "cohort_truth",
           "on_cohort", "pedigree_base"]

COMPONENTS = ("snp", "ibd", "pedigree", "rdr")

#: Generations of ancestry the pedigree matrix traces by default: kinship >= 1/64 (second
#: cousins, whose closest common ancestors are great-grandparents) is captured.
DEFAULT_DEPTH = 3


def is_cohort(x: Any) -> bool:
    return hasattr(x, "pop") and hasattr(x, "idx") and hasattr(x, "genotypes")


def _components(components) -> tuple[str, ...]:
    comps = (components,) if isinstance(components, str) else tuple(components)
    if not comps:
        raise ValueError("components must name at least one of " + ", ".join(COMPONENTS))
    for c in comps:
        if c not in COMPONENTS:
            raise ValueError(f"unknown component {c!r}; use {COMPONENTS}")
    if len(set(comps)) != len(comps):
        raise ValueError(f"components repeat: {comps}")
    return comps


def _split(trait: str) -> tuple[str, str | None]:
    if not isinstance(trait, str) or not trait:
        raise TypeError("greml(cohort, trait, ...): trait must be a trait name (or 'trait.component')")
    t, _, c = trait.partition(".")
    return t, (c or None)


def pedigree_base(cohort, depth: int) -> int | None:
    """Base generation for ``depth`` generations of ancestry above the cohort's earliest
    generation (None when that reaches the founders)."""
    depth = int(depth)
    if depth < 1:
        raise ValueError(f"depth must be >= 1 generation, got {depth}")
    base = min(cohort.generations) - depth - 1
    return None if base < 0 else base


def cohort_inputs(cohort, trait: str, components, covariates=None, pcs: int = 0,
                  depth: int = DEFAULT_DEPTH):
    """``(cohort used, y, list of GRM, covariates or None, components, messages)``."""
    from ..cohort.records import GRM

    comps = _components(components)
    t, c = _split(trait)
    messages: list[str] = []
    used = cohort
    grms = []
    if "rdr" in comps:
        used, rdr = cohort.rdr_grms()
        if used.n < cohort.n:
            messages.append(f"rdr: {cohort.n - used.n} of {cohort.n} members lack parents with "
                            "genotypes and were left out")
    for comp in comps:
        if comp == "snp":
            grms.append(used.grm())
        elif comp == "ibd":
            grms.append(GRM(2.0 * used.ibd_kinship().toarray(), 0, used.idx, "ibd"))
        elif comp == "pedigree":
            base = pedigree_base(used, depth)
            grms.append(GRM(2.0 * used.pedigree_kinship(base_generation=base).toarray(), 0,
                            used.idx, "pedigree"))
        else:
            grms.extend(rdr)
    y = used.phenotype(t, c)
    if np.isnan(y).any():
        raise MissingDataError(f"{trait!r} is undefined for {int(np.isnan(y).sum())} of the "
                               "cohort's members")
    X = used.design(covariates, pcs=pcs)
    return used, y, grms, X, comps, messages


def cohort_truth(cohort, trait: str, comps: Sequence[str], labels: Sequence[str]) -> dict | None:
    """True values of the parameters whose true value is unambiguous (module docstring)."""
    from ..traits.components.genetic import ParentalGenetic
    from ..traits.components.relational import Transmission

    t, c = _split(trait)
    if c is not None:
        return None
    arch = cohort.pop.architecture.spec
    tr = arch[t]
    if tr.link is not None:
        return None
    T = cohort.truth(t)
    var_y = T.var_y[t]
    var_A = T.var_A[t]
    out: dict[str, float] = {}
    genetic = [x for x in comps if x in ("snp", "ibd", "pedigree")]
    if "rdr" not in comps:
        out["h2"] = var_A / var_y
        if len(genetic) == 1:
            out[estimate_name("var", labels[0])] = var_A
            out[estimate_name("h2", labels[0])] = var_A / var_y
        return out
    if comps != ("rdr",):
        return None
    out[estimate_name("var", "o")], out[estimate_name("h2", "o")] = var_A, var_A / var_y
    pg = [x for x in tr.components if isinstance(x, ParentalGenetic)]
    if any(isinstance(x, Transmission) for x in tr.components) or any(x.parent != "both" for x in pg):
        return out
    P = [f"{t}.{x.name}" for x in pg]
    var_p = float(sum(T.covariance(a, b) for a in P for b in P))
    var_op = float(2.0 * sum(T.covariance(f"{t}.A_total", a) for a in P))
    for label, v in (("p", var_p), ("op", var_op)):
        out[estimate_name("var", label)] = v
        out[estimate_name("h2", label)] = v / var_y
    return out


def on_cohort(fn, cohort, trait, components, *, covariates=None, truth=None, pcs: int = 0,
              depth: int = DEFAULT_DEPTH, **kwargs):
    """``fn(y, grms, ...)`` on a cohort's phenotype and relationship matrices (``greml``,
    ``he``), with the truth attached (module docstring)."""
    import time

    t0 = time.time()
    used, y, grms, X, comps, messages = cohort_inputs(
        cohort, trait, ("snp",) if components is None else components, covariates, pcs, depth)
    t_build = time.time() - t0
    if truth is None:
        truth = cohort_truth(used, trait, comps, [g.label for g in grms])
    elif truth is False:
        truth = None
    res = fn(y, grms, covariates=X, truth=truth, **kwargs)
    res.messages[:0] = messages
    res.timing["relationship_matrices"] = t_build
    res.diagnostics.update(trait=trait, components=[g.label for g in grms], n_cohort=cohort.n,
                           n_used_cohort=used.n)
    if "pedigree" in comps:
        res.diagnostics["pedigree_depth"] = int(depth)
    return res
