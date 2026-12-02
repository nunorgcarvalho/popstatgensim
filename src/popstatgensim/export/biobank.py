"""Writers for files that only specific biobank releases ship (formats from public documentation).

=====================  ======================================================================
``ukb.rel``            UK Biobank's relatedness file: space separated, header ``ID1 ID2 HetHet
                       IBS0 Kinship``, pairs related up to the third degree, KING statistics
                       (`king.kin0_pairs`)
``aou.relatedness``    an All of Us-like pairwise relatedness table: tab separated, header
                       ``i.s j.s kin ibd0 ibd1 ibd2``, pairs above ``min_kinship`` with the exact
                       IBD proportions of the simulation (UNVERIFIED layout)
``omop.measurement``   an OMOP ``measurement`` table (long: one row per person and measured
                       value): ``measurement_id person_id measurement_concept_id
                       measurement_date measurement_datetime measurement_type_concept_id
                       value_as_number unit_concept_id measurement_source_value``
=====================  ======================================================================

Which parts are confirmed public documentation and which are placeholders is recorded per preset
in `popstatgensim.export.presets`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import evidence as E
from .ages import ages_at_measurement, birth_dates
from .king import kin0_pairs, kinship_threshold
from .sample_files import _column
from .tables import pair_columns, write_delimited
from .writers import writer

__all__ = ["write_ukb_rel", "write_aou_relatedness", "write_omop_measurement"]


@writer("ukb.rel", kind="pairs")
def write_ukb_rel(ctx, path, *, chrom=None, sex_coding=None, max_degree: int = 3,
                  candidates: str = "ibd", candidate_ratio: float = 0.5,
                  float_format: str = ".6f", sep: str = " ") -> list[Path]:
    """UK Biobank-style relatedness file (see the module notes).

    Options as `king.write_kin0` (``max_degree`` 3: the release lists pairs up to third degree),
    plus ``float_format`` (the real file's precision is an unverified placeholder) and ``sep``.
    """
    pi, pj, st = kin0_pairs(ctx, max_degree, candidates, candidate_ratio)
    cols = pair_columns(ctx, pi, pj, {k: st[k] for k in ("HetHet", "IBS0", "Kinship")},
                        order="sample", fid=False, names=("ID1", "ID2"))
    p = write_delimited(path, cols, sep=sep, float_format=float_format)
    E.record_profile(ctx, p, {
        "tool": "king", "version": "2.3.2 statistics", "mode": "ukb relatedness file",
        "profile": "ukb_rel", "max_degree": max_degree, "candidates": candidates,
        "candidate_ratio": candidate_ratio,
        "inclusion_rule": f"Kinship > {kinship_threshold(max_degree):.6g} "
                          f"(2^-(degree+1.5), third degree)"})
    return [p]


@writer("aou.relatedness", kind="pairs")
def write_aou_relatedness(ctx, path, *, chrom=None, sex_coding=None, min_kinship: float = 0.1,
                          names: tuple = ("i.s", "j.s"), float_format: str = ".6f",
                          sep: str = "\t") -> list[Path]:
    """Pairwise ``kin ibd0 ibd1 ibd2`` of pairs with ``kin > min_kinship`` (module notes).

    ``kin`` is the exact kinship (``ibd1 / 4 + ibd2 / 2`` over the genome) and ``ibd0/1/2`` the
    exact IBD proportions, in sample order. Real tables come from Hail's ``pc_relate`` on
    genotypes, whose estimates are noisy and can fall outside [0, 1]; these are exact.
    """
    s = E.summary(ctx, 0.0)
    keep = s.kinship > min_kinship
    cols = pair_columns(ctx, s.i[keep], s.j[keep],
                        {"kin": s.kinship[keep], "ibd0": s.ibd0[keep], "ibd1": s.ibd1[keep],
                         "ibd2": s.ibd2[keep]}, order="sample", fid=False, names=tuple(names))
    p = write_delimited(path, cols, sep=sep, float_format=float_format)
    E.record_profile(ctx, p, {
        "tool": "pc_relate-like (exact)", "mode": "relatedness table", "profile": "aou_relatedness",
        "min_kinship": min_kinship, "inclusion_rule": f"kin > {min_kinship}"})
    return [p]


def _dates(ctx, ages: np.ndarray) -> np.ndarray:
    """(n,) ``datetime64[D]`` of birth date + age (NaT where the age is NaN)."""
    month, day = birth_dates(ctx)
    year = (ctx.birth_years - 1970).astype("datetime64[Y]")
    birth = (year.astype("datetime64[M]") + (month - 1).astype("timedelta64[M]")
             ).astype("datetime64[D]") + (day - 1).astype("timedelta64[D]")
    days = np.rint(np.nan_to_num(ages, nan=0.0) * 365.25).astype(np.int64)
    out = birth + days.astype("timedelta64[D]")
    out[~np.isfinite(ages)] = np.datetime64("NaT")
    return out


@writer("omop.measurement", kind="other")
def write_omop_measurement(ctx, path, *, chrom=None, sex_coding=None,
                           measurements: list | None = None, sep: str = ",",
                           missing: str = "", reference_year: int = 2020,
                           age_hook: str | None = None, type_concept_id: str = "0",
                           float_format: str | None = None) -> list[Path]:
    """An OMOP ``measurement`` table of ``measurements`` (see the module notes).

    ``measurements`` is a list of ``{"name": <measurement_source_value>, "source": "trait:y",
    "concept_id": <measurement_concept_id>, "unit_concept_id": <optional>}``; ``source`` is any
    value source of the ``table`` writer. Each person's measurement date is the birth date
    (`ages.birth_dates`) plus the person's age at measurement (``age_hook`` or ``reference_year``
    minus the birth year, see `popstatgensim.export.ages`). A missing value (the layout's
    phenotype missingness) gives no row, as in OMOP. Withdrawn samples are not released.
    """
    if not measurements:
        raise ValueError("omop.measurement needs measurements=[{name, source, concept_id}, ...]")
    keep = np.flatnonzero(ctx.samples.released)
    ages = ages_at_measurement(ctx, reference_year, age_hook)
    date = _dates(ctx, ages).astype("datetime64[D]").astype(str)
    date = np.where(np.isfinite(ages), date, missing)
    rows: dict[str, list] = {k: [] for k in (
        "person_id", "measurement_concept_id", "measurement_date", "value_as_number",
        "unit_concept_id", "measurement_source_value")}
    for m in measurements:
        v = np.asarray(_column(ctx, m["source"], None, missing, int(reference_year)),
                       dtype=np.float64)
        ok = keep[np.isfinite(v[keep])]
        rows["person_id"].append(ctx.samples.iid[ok])
        rows["measurement_concept_id"].append(np.full(ok.size, str(m["concept_id"])))
        rows["measurement_date"].append(date[ok])
        rows["value_as_number"].append(v[ok])
        rows["unit_concept_id"].append(np.full(ok.size, str(m.get("unit_concept_id", "0"))))
        rows["measurement_source_value"].append(np.full(ok.size, str(m["name"])))
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    # person-major order, measurements in the order given
    pos = {iid: k for k, iid in enumerate(ctx.samples.iid.tolist())}
    order = np.argsort(np.array([pos[i] for i in cat["person_id"].tolist()]), kind="stable")
    cat = {k: v[order] for k, v in cat.items()}
    n = order.size
    cols = {
        "measurement_id": np.arange(1, n + 1, dtype=np.int64),
        "person_id": cat["person_id"],
        "measurement_concept_id": cat["measurement_concept_id"],
        "measurement_date": cat["measurement_date"],
        "measurement_datetime": np.full(n, missing),
        "measurement_type_concept_id": np.full(n, str(type_concept_id)),
        "value_as_number": cat["value_as_number"],
        "unit_concept_id": cat["unit_concept_id"],
        "measurement_source_value": cat["measurement_source_value"]}
    return [write_delimited(path, cols, sep=sep, missing=missing, float_format=float_format)]
