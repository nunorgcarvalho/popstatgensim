"""The ascertainment record of a cohort, written next to the cohort by the exports.

A cohort drawn by a design (`Cohort.ascertain`, `cohort.sampling.sample_cohort`) carries an
`AscertainmentRecord` (``cohort.ascertainment``). The exports write it as

* ``ascertainment.json``: the record (design, digest, seed, per-stage counts, composition of the
  population and of the cohort by sex, community and birth year), counts only;
* ``ascertainment.md``: the card, the same in words.

Neither file names an individual. With ``person=True`` an export that already writes per-person
files adds a per-person column or table (the stage that included each member, as a stage name),
only for a cohort whose members are exactly those of the draw. A cohort without a record writes
nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["ascertainment_files", "write_ascertainment", "member_stage_names"]

STEM = "ascertainment"


def ascertainment_files(directory, stem: str = STEM) -> tuple[Path, Path]:
    """The JSON and markdown paths `write_ascertainment` writes in ``directory``."""
    d = Path(directory)
    return d / f"{stem}.json", d / f"{stem}.md"


def write_ascertainment(cohort, directory, *, stem: str = STEM) -> list[Path]:
    """Write ``<stem>.json`` (the record) and ``<stem>.md`` (the card) of ``cohort`` into
    ``directory``; returns the paths, or an empty list when the cohort has no record."""
    rec = getattr(cohort, "ascertainment", None)
    if rec is None:
        return []
    Path(directory).mkdir(parents=True, exist_ok=True)
    jp, mp = ascertainment_files(directory, stem)
    jp.write_text(json.dumps(rec.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    mp.write_text(rec.card().rstrip("\n") + "\n", encoding="utf-8")
    return [jp, mp]


def member_stage_names(cohort) -> np.ndarray | None:
    """For each member of ``cohort``, the name of the stage of ``sample`` that first included it
    (a (n,) str array in cohort order), or None when the cohort has no record or its members are
    no longer those of the draw (a later step took parents in or sampled some)."""
    rec = getattr(cohort, "ascertainment", None)
    if rec is None or rec.members is None or rec.included_by is None:
        return None
    if rec.info.get("then") or not np.array_equal(np.asarray(rec.members), cohort.idx):
        return None
    names = np.asarray(rec.info["sample"], dtype=object)
    return names[np.asarray(rec.included_by, dtype=np.int64)].astype(str)
