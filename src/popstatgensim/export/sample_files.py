"""Per-sample writers: phenotype/covariate tables (``table``), pedigrees (``pedigree``) and sample
lists (``sample_list``).

``table``
    One row per sample (withdrawn samples excluded unless ``rows="all"``), columns chosen by
    the output's ``columns`` option, an ordered mapping header -> source:

    ==========================  ===========================================================
    ``"fid"``, ``"iid"``        the sample's ids
    ``"sex"``                   sex in the output's `sex_coding` (required when used)
    ``"sex:<coding>"``          sex in the named coding (``"sex:omop"``), whatever the output's
    ``"year_of_birth"``         year of birth (`ExportContext.birth_years`)
    ``"age"``                   age in whole years at measurement: by default ``age_year``
                                (option, default 2010) minus the birth year; ``age_hook``
                                (option) replaces it (see `popstatgensim.export.ages`)
    ``"month_of_birth"``,       month 1-12 and day 1-28 of birth, and ``YYYY-MM-DD``
    ``"day_of_birth"``,         (`ages.birth_dates`)
    ``"birth_date"``
    ``"trait:<ref>"``           a trait's observed value (``"y"``) or a stored component
                                (``"y.additive"``)
    ``"pc:<k>"``                the k-th genotype principal component (1-based)
    ``"attr:<name>"``           a population attribute (``"deme"``, ``"x"``, ...)
    ``"const:<text>"``          a constant
    ==========================  ===========================================================

    A UK Biobank-style CSV is ``columns={"eid": "iid", "31-0.0": "sex", "34-0.0":
    "year_of_birth", "50-0.0": "trait:height"}`` with ``sep=","``, ``missing=""`` and
    ``sex_coding="ukb"``; a PLINK/GCTA-style covariate file is ``{"FID": "fid", "IID": "iid",
    "cov_SEX": "sex", "cov_AGE": "age"}`` with ``sep="\\t"``.

    Missing values are drawn per source, not per table, so a value missing in one table is
    missing in every table of the export: trait values at `Missingness.phenotype`, birth
    years, ages, PCs and attributes at `Missingness.covariate`, sex at
    `Missingness.sex_unknown` (drawn once for the whole export). Options: ``sep`` (default
    tab), ``header`` (True), ``missing`` (default `MissingCodes.table`), ``rows``
    (``"released"`` or ``"all"``), ``float_format`` (see `tables.format_column`),
    ``age_year``.
``pedigree``
    ``FID IID FATHER_ID MOTHER_ID`` (``columns`` renames them), one row per released sample; a
    parent is named only when exported and released, otherwise ``missing_parent`` (default
    `MissingCodes.parent`). Options ``sep``, ``header``.
``sample_list``
    Headerless ``FID IID`` (option ``iid_only``: IID alone) of ``which`` = ``"released"``,
    ``"withdrawn"`` or ``"all"`` samples. Options ``sep``, ``header``.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from ..core.errors import MissingDataError
from .coding import sex_coding as sex_coding_of
from .ages import ages_at_measurement, birth_dates
from .tables import write_delimited
from .writers import writer

__all__ = ["write_table", "write_pedigree", "write_sample_list", "SOURCES"]

SOURCES = ("fid", "iid", "sex", "sex:", "year_of_birth", "month_of_birth", "day_of_birth",
           "birth_date", "age", "trait:", "pc:", "attr:", "const:")

_SEPS = {"\t", ",", " "}


def _sep(sep: str) -> str:
    if sep not in _SEPS:
        raise ValueError(f"sep must be a tab, ',' or ' ', got {sep!r}")
    return sep


def _rows(ctx, rows: str) -> np.ndarray:
    if rows == "released":
        return ctx.samples.released
    if rows == "all":
        return np.ones(ctx.n, dtype=bool)
    raise ValueError(f"rows must be 'released' or 'all', got {rows!r}")


def _missing_mask(ctx, source: str, rate: float) -> np.ndarray:
    if rate <= 0:
        return np.zeros(ctx.n, dtype=bool)
    return ctx.rng("missing_values", zlib.crc32(source.encode())).random(ctx.n) < rate


def _column(ctx, source: str, sex_coding, missing: str, age_year: int, age_hook=None):
    """(n,) values of ``source`` with injected missingness (NaN / None)."""
    miss = ctx.layout.missingness
    s = ctx.samples
    if source == "fid":
        return s.fid
    if source == "iid":
        return s.iid
    if source.startswith("sex:"):        # a sex column in a coding of its own (e.g. "sex:omop")
        return sex_coding_of(source[4:]).encode(s.sex, missing)
    if source == "sex":
        if sex_coding is None:
            raise ValueError("a 'sex' column needs the output's sex_coding (e.g. 'ukb' or "
                             "'plink'); there is no default")
        return sex_coding.encode(s.sex, missing)
    if source in ("year_of_birth", "age", "month_of_birth", "day_of_birth", "birth_date"):
        if source == "age":
            v = ages_at_measurement(ctx, age_year, age_hook)
        elif source == "year_of_birth":
            v = ctx.birth_years.astype(np.float64)
        elif source == "birth_date":
            month, day = birth_dates(ctx)
            v = np.array([f"{y:04d}-{m:02d}-{d:02d}" for y, m, d in
                          zip(ctx.birth_years.tolist(), month.tolist(), day.tolist())],
                         dtype=object)
        else:
            v = birth_dates(ctx)[0 if source == "month_of_birth" else 1].astype(np.float64)
        rate = miss.covariate
    else:
        kind, _, arg = source.partition(":")
        if not arg:
            raise ValueError(f"unknown column source {source!r}; sources: {SOURCES}")
        if kind == "const":
            return np.full(ctx.n, arg, dtype=object)
        if kind == "trait":
            t, _, comp = arg.partition(".")
            vals = ctx.cohort.pop.values
            if not vals.has(t, comp or None):
                raise MissingDataError(f"no stored values for trait {arg!r}")
            v = np.asarray(ctx.cohort.phenotype(t, comp or None), dtype=np.float64)
            rate = miss.phenotype
        elif kind == "pc":
            k = int(arg)
            if k < 1:
                raise ValueError(f"PCs are numbered from 1, got {source!r}")
            v = ctx.pcs(k)[:, k - 1].astype(np.float64)
            rate = miss.covariate
        elif kind == "attr":
            v = np.asarray(ctx.cohort.attr(arg))
            rate = miss.covariate
        else:
            raise ValueError(f"unknown column source {source!r}; sources: {SOURCES}")
    mask = _missing_mask(ctx, source, rate)
    if mask.any():
        if v.dtype.kind == "f":
            v = v.copy()
            v[mask] = np.nan
        else:
            v = v.astype(object)
            v[mask] = None
    if v.dtype.kind == "f" and source in ("year_of_birth", "age", "month_of_birth",
                                          "day_of_birth"):
        v = np.array([None if not np.isfinite(x) else int(x) for x in v.tolist()], dtype=object)
    return v


@writer("table", kind="samples", sex="configurable")
def write_table(ctx, path, *, chrom=None, sex_coding=None, columns: dict | None = None,
                sep: str = "\t", header: bool = True, missing: str | None = None,
                rows: str = "released", float_format: str | None = None,
                age_year: int = 2010, age_hook: str | None = None) -> list[Path]:
    """Write a per-sample table (see the module notes)."""
    if not columns:
        raise ValueError("a table needs columns={header: source, ...}")
    missing = ctx.layout.missing.table if missing is None else missing
    sep = _sep(sep)
    if sep == " " and missing == "":
        raise ValueError("an empty missing value needs a tab or ',' delimiter")
    uses_sex = "sex" in columns.values()
    if sex_coding is not None and not uses_sex:
        raise ValueError("sex_coding is set but the table has no 'sex' column")
    keep = _rows(ctx, rows)
    cols = {h: np.asarray(_column(ctx, src, sex_coding, missing, int(age_year), age_hook))[keep]
            for h, src in columns.items()}
    return [write_delimited(path, cols, sep=sep, header=header, missing=missing,
                            float_format=float_format)]


@writer("pedigree", kind="samples")
def write_pedigree(ctx, path, *, chrom=None, sex_coding=None,
                   columns: tuple = ("FID", "IID", "FATHER_ID", "MOTHER_ID"), sep: str = "\t",
                   header: bool = True, missing_parent: str | None = None) -> list[Path]:
    """Write a pedigree file (see the module notes)."""
    if len(columns) != 4:
        raise ValueError("columns names FID, IID, father and mother (4 names)")
    keep = ctx.samples.released
    miss = ctx.layout.missing.parent if missing_parent is None else missing_parent
    s = ctx.samples
    cols = dict(zip(columns, (s.fid[keep], s.iid[keep],
                              ctx.parent_ids("father", miss, keep)[keep],
                              ctx.parent_ids("mother", miss, keep)[keep])))
    return [write_delimited(path, cols, sep=_sep(sep), header=header)]


@writer("sample_list", kind="samples")
def write_sample_list(ctx, path, *, chrom=None, sex_coding=None, which: str = "released",
                      iid_only: bool = False, sep: str = "\t",
                      header: bool = False) -> list[Path]:
    """Write a sample list (see the module notes)."""
    s = ctx.samples
    keep = {"released": s.released, "withdrawn": s.withdrawn,
            "all": np.ones(ctx.n, dtype=bool)}.get(which)
    if keep is None:
        raise ValueError(f"which must be 'released', 'withdrawn' or 'all', got {which!r}")
    cols = {"IID": s.iid[keep]} if iid_only else {"FID": s.fid[keep], "IID": s.iid[keep]}
    return [write_delimited(path, cols, sep=_sep(sep), header=header)]
