"""Sample identifiers shared by every export (PLINK, phenotype tables, GCTA, the bundle).

* **IID** = ``"<prefix><global index>"``, e.g. ``"i1532"`` with the default prefix ``"i"``. The
  global index is the individual's row in ``pop.individuals``, so an individual has the same id
  in every file and every cohort drawn from the same population. The prefix must be non-empty
  (PLINK reads a parent id ``"0"`` as missing, and global index 0 exists); simmgr passes its
  population alias, e.g. ``"simB1a2b3c_"``.
* **FID**, ``fid="sibship"`` (default): full siblings share ``"<prefix><mother>_<father>"``
  (the parents' global indices); an individual without both parents (a founder) is its own
  family, FID = IID. ``fid="iid"`` sets FID = IID for everyone; an (n,) array of strings is used
  as given (e.g. one constant population alias for everyone).
* **PAT** / **MAT** = the parents' IIDs. ``parents="in_export"`` (the default of the PLINK
  ``.fam``) writes a parent only when it is among the exported individuals and ``"0"``
  otherwise: PLINK 1.9 counts anyone with a non-zero parental id as a non-founder, whether or
  not the parent is in the data, so writing absent parents would leave a one-generation cohort
  with no founders (and empty founder-only statistics such as ``--freq``). ``parents="all"``
  writes every known parent (``"0"`` only for founders); ``"none"`` writes ``"0"`` everywhere.
* **SEX** in PLINK coding: 1 male, 2 female.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DEFAULT_PREFIX", "individual_ids", "family_ids", "sample_table", "resolve"]

DEFAULT_PREFIX = "i"


def _check_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("the id prefix must be a non-empty string (a bare index could be '0', "
                         "which PLINK reads as a missing parent)")
    if any(ch.isspace() for ch in prefix):
        raise ValueError("the id prefix must not contain whitespace")
    return prefix


def individual_ids(idx, prefix: str = DEFAULT_PREFIX) -> np.ndarray:
    """(n,) str ids ``"<prefix><global index>"`` of global indices ``idx``."""
    prefix = _check_prefix(prefix)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    return np.array([f"{prefix}{i}" for i in idx.tolist()], dtype=str) if idx.size \
        else np.zeros(0, dtype=str)


def family_ids(pop, idx, prefix: str = DEFAULT_PREFIX, fid="sibship") -> np.ndarray:
    """(n,) str family ids of global indices ``idx`` (see the module notes)."""
    prefix = _check_prefix(prefix)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    if isinstance(fid, str):
        if fid == "iid":
            return individual_ids(idx, prefix)
        if fid != "sibship":
            raise ValueError(f"fid must be 'sibship', 'iid' or an (n,) array of strings, got {fid!r}")
        if pop is None:
            return individual_ids(idx, prefix)
        par = pop.individuals.parents_of(idx)
        out = individual_ids(idx, prefix).astype(object)
        has = (par[:, 0] >= 0) & (par[:, 1] >= 0)
        out[has] = [f"{prefix}{m}_{f}" for m, f in par[has].tolist()]
        return out.astype(str) if out.size else np.zeros(0, dtype=str)
    a = np.asarray(fid, dtype=str).reshape(-1)
    if a.shape != idx.shape:
        raise ValueError(f"an explicit fid needs one entry per individual ({idx.size})")
    if any(not s or any(ch.isspace() for ch in s) for s in a.tolist()):
        raise ValueError("family ids must be non-empty and contain no whitespace")
    return a


def resolve(data, pop=None):
    """``(pop, idx, view)`` from a `Cohort` or a `GenotypeView` (``pop`` may be None for a
    view, which then has no pedigree, sex or values)."""
    from ..cohort.genotypes import GenotypeView

    if isinstance(data, GenotypeView):
        return pop, np.asarray(data.individuals, dtype=np.int64), data
    if hasattr(data, "pop") and hasattr(data, "idx"):
        if pop is not None and pop is not data.pop:
            raise ValueError("pop= differs from the cohort's population")
        return data.pop, np.asarray(data.idx, dtype=np.int64), data.genotypes
    raise TypeError(f"expected a Cohort or a GenotypeView, got {type(data).__name__}")


def sample_table(pop, idx, prefix: str = DEFAULT_PREFIX, fid="sibship",
                 parents: str = "in_export") -> dict[str, np.ndarray]:
    """``FID``, ``IID``, ``PAT``, ``MAT`` (str) and ``SEX`` (PLINK code, int) columns.

    ``parents`` is ``"in_export"`` (parents among ``idx`` only), ``"all"`` or ``"none"``; see
    the module notes. Without a population (``pop=None``) FID = IID, parents are ``"0"`` and
    sex is 0 (unknown).
    """
    if parents not in ("in_export", "all", "none"):
        raise ValueError(f"parents must be 'in_export', 'all' or 'none', got {parents!r}")
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    iid = individual_ids(idx, prefix)
    n = idx.size
    if pop is None:
        zeros = np.full(n, "0", dtype=object).astype(str) if n else np.zeros(0, dtype=str)
        return {"FID": family_ids(None, idx, prefix, fid), "IID": iid, "PAT": zeros,
                "MAT": zeros.copy(), "SEX": np.zeros(n, dtype=np.int64)}
    par = pop.individuals.parents_of(idx)
    if parents == "none":
        par[:] = -1
    elif parents == "in_export":
        par[~np.isin(par, idx)] = -1
    cols = {}
    for name, k in (("PAT", 1), ("MAT", 0)):
        p = par[:, k]
        s = np.full(n, "0", dtype=object)
        s[p >= 0] = individual_ids(p[p >= 0], prefix)
        cols[name] = s.astype(str) if n else np.zeros(0, dtype=str)
    sex = np.asarray(pop.individuals.sex)[idx]
    return {"FID": family_ids(pop, idx, prefix, fid), "IID": iid, **cols,
            "SEX": np.where(sex == 1, 1, 2).astype(np.int64)}
