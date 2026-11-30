"""Phenotype and covariate tables, and GCTA GRMs, with the ids of `popstatgensim.io.ids`.

Tables are ``FID IID value ...`` text files, the layout PLINK (``--pheno``, ``--covar``) and GCTA
(``--pheno``, ``--covar``, ``--qcovar``) read. With ``header=True`` (default) the first line
names the columns (``FID IID <name> ...``), which PLINK uses for ``--pheno-name``; GCTA expects
no header, so pass ``header=False, missing="-9"`` for GCTA. Values are written with Python's
shortest exact float repr; undefined values (NaN) as ``missing``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..core.errors import MissingDataError
from .ids import DEFAULT_PREFIX, family_ids, individual_ids

__all__ = ["write_table", "write_phenotypes", "write_covariates", "write_grm", "phenotype_columns"]


def _fmt(col: np.ndarray, missing: str) -> list[str]:
    a = np.asarray(col)
    if a.dtype.kind in "iub":
        return [str(int(v)) for v in a.tolist()]
    if a.dtype.kind == "f":
        return [repr(v) if np.isfinite(v) else missing for v in a.astype(np.float64).tolist()]
    return [str(v) for v in a.tolist()]


def write_table(path, fid, iid, columns: dict, *, header: bool = True, missing: str = "NA",
                sep: str = "\t") -> str:
    """Write ``FID IID <columns...>`` rows; ``columns`` maps names to (n,) arrays."""
    path = os.fspath(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fid, iid = np.asarray(fid, dtype=str), np.asarray(iid, dtype=str)
    n = iid.shape[0]
    for name, col in columns.items():
        if np.shape(col) != (n,):
            raise ValueError(f"column {name!r} must have one value per individual ({n})")
        if any(ch.isspace() for ch in str(name)):
            raise ValueError(f"column name {name!r} contains whitespace")
    cols = [_fmt(c, missing) for c in columns.values()]
    with open(path, "w", encoding="utf-8") as fh:
        if header:
            fh.write(sep.join(["FID", "IID", *map(str, columns)]) + "\n")
        for r, (f, i) in enumerate(zip(fid.tolist(), iid.tolist())):
            fh.write(sep.join([f, i, *(c[r] for c in cols)]) + "\n")
    return path


def phenotype_columns(cohort, traits=None) -> dict[str, np.ndarray]:
    """``{ref: (n,) values}`` for ``traits``: names (observed values) or ``"trait.component"``
    refs; default every trait with an observed value, in declaration order."""
    vals = cohort.pop.values
    if traits is None:
        traits = [t for t in vals.traits() if vals.has(t, None)]
    elif isinstance(traits, str):
        traits = [traits]
    out = {}
    for ref in traits:
        t, _, c = str(ref).partition(".")
        if not vals.has(t, c or None):
            raise MissingDataError(f"no stored values for {ref!r}")
        out[str(ref)] = cohort.phenotype(t, c or None)
    return out


def write_phenotypes(cohort, path, traits=None, *, id_prefix: str = DEFAULT_PREFIX, fid="sibship",
                     header: bool = True, missing: str = "NA") -> str:
    """Write a phenotype table ``FID IID <trait> ...`` of a cohort.

    ``traits`` are trait names (observed values ``y``) or ``"trait.component"`` refs (any
    stored component, e.g. ``"y.A"`` or ``"d.liability"``); default every trait.
    """
    cols = phenotype_columns(cohort, traits)
    return write_table(path, family_ids(cohort.pop, cohort.idx, id_prefix, fid),
                       individual_ids(cohort.idx, id_prefix), cols, header=header,
                       missing=missing)


def write_covariates(cohort, path, covariates=(), *, pcs: int = 0,
                     id_prefix: str = DEFAULT_PREFIX, fid="sibship", header: bool = True,
                     missing: str = "NA") -> str:
    """Write a covariate table ``FID IID <covariate> ... [PC1 ...]`` of a cohort.

    ``covariates`` are attribute names (``"sex"`` as 0 female / 1 male, ``"deme"``,
    ``"generation"``, ``"x"``, ``"ancestry_<deme>"``, ...) or trait refs, written as they are
    (one column each; categorical ones are for GCTA's ``--covar``, numeric ones for
    ``--qcovar``); ``pcs`` appends the leading genotype principal components ``PC1..PCk``.
    """
    if isinstance(covariates, str):
        covariates = [covariates]
    cols: dict[str, np.ndarray] = {}
    for name in covariates:
        try:
            cols[name] = cohort.attr(name)
        except MissingDataError:
            cols.update(phenotype_columns(cohort, [name]))
    if pcs:
        scores = cohort.pca(int(pcs)).scores
        for k in range(scores.shape[1]):
            cols[f"PC{k + 1}"] = scores[:, k]
    if not cols:
        raise ValueError("no covariates requested")
    return write_table(path, family_ids(cohort.pop, cohort.idx, id_prefix, fid),
                       individual_ids(cohort.idx, id_prefix), cols, header=header,
                       missing=missing)


def write_grm(grm, prefix, pop=None, *, id_prefix: str = DEFAULT_PREFIX, fid="sibship") -> list[str]:
    """`GRM.to_gcta` with the export ids: ``.grm.id`` gets ``FID<TAB>IID`` of the GRM's
    individuals (global indices), so GCTA matches it to the ``.fam`` and phenotype files.

    ``pop`` gives the sibship family ids (without it, FID = IID).
    """
    iid = individual_ids(grm.individuals, id_prefix)
    paths = grm.to_gcta(prefix, ids=iid)
    f = family_ids(pop, grm.individuals, id_prefix, fid)
    with open(paths[2], "w", encoding="utf-8") as fh:
        fh.writelines(f"{a}\t{b}\n" for a, b in zip(f.tolist(), iid.tolist()))
    return paths
