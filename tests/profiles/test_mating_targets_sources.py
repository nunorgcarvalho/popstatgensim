"""UK fertility source transcriptions and their target sets load and are internally consistent.

The transcriptions (``profiles/data/mating_targets/sources/``) are published aggregates copied as
printed; these tests check that they parse, that the target sets built on them load through the
harness loader, and that the printed distributions add up to their printed totals and means.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from popstatgensim.profiles import mating_fit as MF

SOURCES = Path(MF.__file__).resolve().parents[1] / "data" / "mating_targets" / "sources"
COUNTS = [str(k) for k in range(15)] + ["15+"]

# Rows whose printed counts do not add up to the printed total (flagged in the transcription notes).
KNOWN_SUM_OFFSETS = {("B.32", "census_date"): -1, ("B.1", "13"): 20, ("B.1", "14"): 60}
# Per cent childless printed 0.05 above the value recomputed from the counts (which falls between
# .x45 and .x50: double rounding); flagged in the transcription notes.
DOUBLE_ROUNDED = {("C.11", "census_date"), ("C.13", "census_date"), ("C.18", "census_date"),
                  ("C.24", "census_date")}


def _load(name: str) -> dict:
    with open(SOURCES / name) as handle:
        return yaml.safe_load(handle)


def _check_distribution(row: dict, key: tuple[str, str]) -> None:
    counts = [row.get(k) or 0 for k in COUNTS]
    total = row["total"]
    assert sum(counts) - total == KNOWN_SUM_OFFSETS.get(key, 0), key
    mean = sum(k * c for k, c in zip(range(16), counts)) / total
    assert mean == pytest.approx(row["mean"], abs=0.006), key
    tolerance = 0.056 if key in DOUBLE_ROUNDED else 0.051
    assert 100 * counts[0] / total == pytest.approx(row["pct_childless"], abs=tolerance), key


@pytest.mark.parametrize("name", ["uk_family_census_1946", "uk_birth_intervals_1941_1971"])
def test_target_sets_load(name):
    targets = MF.target_set(name)
    assert targets.name == name


def test_every_source_file_parses():
    files = sorted(SOURCES.glob("*.yaml"))
    assert len(files) == 10
    for path in files:
        data = yaml.safe_load(path.read_text())
        assert data["kind"] == "source_transcription", path.name
        for key in ("source", "table", "pages", "population", "units", "transcribed", "verification"):
            assert data.get(key), (path.name, key)


def test_family_census_B_census_rows_add_up():
    data = _load("glassgrebenik1954_tables_B_by_marriage_year.yaml")
    assert len(data["tables"]) == 37
    for table in data["tables"]:
        _check_distribution(table["census_date"], (table["table"], "census_date"))
        means = table["by_duration"]["mean"]
        childless = table["by_duration"]["pct_childless"]
        assert len(means) == len(childless) == len(table["by_duration"]["durations"])
        printed = [m for m in means if m is not None]
        assert printed == sorted(printed), table["table"]


def test_family_census_B1_by_duration_rows_add_up():
    data = _load("glassgrebenik1954_table_B1_1900_09_full.yaml")
    columns = data["columns"]
    for values in data["rows"]:
        row = dict(zip(columns, values))
        _check_distribution(row, ("B.1", str(row["duration"])))


def test_family_census_C_rows_add_up():
    data = _load("glassgrebenik1954_tables_C_by_age_at_marriage.yaml")
    assert len(data["rows"]) == 40
    for row in data["rows"]:
        _check_distribution(row, (row["table"], row["row"]))


def test_family_census_D1_matches_C_means():
    """Table D.1's means by age at marriage repeat the census-date means of Tables C.1-C.9."""
    d_rows = _load("glassgrebenik1954_tables_D1_D2_census_date.yaml")["rows"]
    d1 = d_rows[0][1:10]
    c_rows = _load("glassgrebenik1954_tables_C_by_age_at_marriage.yaml")["rows"]
    assert d1 == [row["mean"] for row in c_rows[:9]]


def test_birth_interval_tables_shape():
    medians = _load("nibhrolchain1987_table3_median_intervals.yaml")
    assert medians["columns"] == ["year", "age_at_marriage", "Bm1", "B12", "B23", "B34", "B45"]
    for row in medians["rows"]:
        assert len(row) == len(medians["columns"])
    distributions = _load("nibhrolchain1987_table5_interval_distributions.yaml")
    for rows in distributions["rows"].values():
        for row in rows:
            assert len(row) == len(distributions["columns"])
    family_size = _load("nibhrolchain1987_table7_period_family_size.yaml")
    for row in family_size["rows"]:
        assert 99 <= sum(row[1:]) <= 101, row[0]


def test_birth_interval_targets_follow_the_transcriptions():
    """Each entry of uk_birth_intervals_1941_1971 is the stated average of the transcribed rows:
    Table 3 medians and Table 4 interquartile ranges over 1951-1966 (months to years), Table 5 bins over 1951, 1956, 1961, 1966."""
    import numpy as np

    T = {e.id: e for e in MF.target_set("uk_birth_intervals_1941_1971")}
    t3 = yaml.safe_load((SOURCES / "nibhrolchain1987_table3_median_intervals.yaml").read_text())
    t5 = yaml.safe_load((SOURCES / "nibhrolchain1987_table5_interval_distributions.yaml").read_text())
    for name in ("B12", "B23"):
        i = t3["columns"].index(name)
        rows = [r[i] for r in t3["rows"] if str(r[0]).isdigit() and 1951 <= int(r[0]) <= 1966]
        assert len(rows) == 16
        assert T[f"{name}_median"].value == pytest.approx(np.mean(rows) / 12, abs=1e-4)
    t4 = yaml.safe_load((SOURCES / "nibhrolchain1987_table4_interquartile_ranges.yaml").read_text())
    for name in ("B12", "B23"):
        i = t4["columns"].index(name)
        rows = [r[i] for r in t4["rows"] if str(r[0]).isdigit() and 1951 <= int(r[0]) <= 1966]
        assert len(rows) == 16
        assert T[f"{name}_iqr"].value == pytest.approx(np.mean(rows) / 12, abs=1e-4)
    years = [t5["columns"].index(y) for y in ("1951", "1956", "1961", "1966")]
    for name, birth in (("B12", "birth_2"), ("B23", "birth_3")):
        rows = t5["rows"][birth]
        share = lambda bins: np.mean([sum(r[j] for r in rows if r[0] in bins) / 100 for j in years])  # noqa: E731
        assert T[f"{name}_under_24m"].value == pytest.approx(share({"0-11", "12-23"}), abs=1e-4)
        assert T[f"{name}_under_12m"].value == pytest.approx(share({"0-11"}), abs=1e-4)
        assert T[f"{name}_under_60m"].value == pytest.approx(1 - share({"60+"}), abs=1e-4)
