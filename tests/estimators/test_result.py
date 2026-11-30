"""EstimateResult: construction from a Falconer-style record, compare(), to_dict()."""

import json
import math
import sys
from typing import NamedTuple

import numpy as np
import pytest

from popstatgensim.core.errors import OptionalDependencyError
from popstatgensim.estimators import EstimateResult, versions
from popstatgensim.estimators._falconer import falconer


class _Row(NamedTuple):
    name: str
    estimate: float
    se: float


class _FakeRecord:
    """Duck-typed stand-in for falconer.results.Result."""

    def __init__(self, rows):
        self._rows = rows
        self.messages = ["line 1"]
        self.timing = {"fit": 0.5}
        self.diagnostics = {"converged": True, "nested": {"a": 1}}

    def table(self):
        return [_Row(*r) for r in self._rows]


def test_from_falconer_renames_and_copies():
    rec = _FakeRecord([("var_1", 0.4, 0.1), ("var_e", 0.6, 0.1), ("h2", 0.4, math.nan)])
    r = EstimateResult.from_falconer(rec, "greml", {"var_1": "var_snp", "h2": None},
                                     truth={"var_snp": 0.5}, diagnostics={"extra": 2})
    assert list(r.params) == ["var_snp", "var_e"]
    assert r.params["var_snp"] == (0.4, 0.1)
    assert r.messages == ["line 1"] and r.timing == {"fit": 0.5}
    assert r.diagnostics["converged"] is True and r.diagnostics["extra"] == 2
    assert r.raw is rec and r.truth == {"var_snp": 0.5}
    assert set(r.versions) >= {"popstatgensim", "numpy", "falconer"}
    r2 = EstimateResult.from_falconer(rec, "x", lambda s: s.upper())
    assert list(r2.params) == ["VAR_1", "VAR_E", "H2"]
    with pytest.raises(ValueError, match="both named"):
        EstimateResult.from_falconer(rec, "x", lambda s: "same")


def test_compare_z_scores():
    r = EstimateResult("m", {"a": (1.5, 0.25), "b": (2.0, math.nan), "c": (0.0, 0.0)},
                       truth={"a": 1.0, "b": 1.0, "c": 1.0, "missing": 3.0})
    rows = {row[0]: row for row in r.compare()}
    assert rows["a"] == ("a", 1.5, 0.25, 1.0, 2.0)
    assert math.isnan(rows["b"][4]) and math.isnan(rows["c"][4])
    assert all(math.isnan(v) for v in (rows["missing"][1], rows["missing"][2], rows["missing"][4]))
    assert [row[0] for row in r.compare()] == ["a", "b", "c", "missing"]
    assert EstimateResult("m", {"a": (1.0, 1.0)}).compare() == []


def test_to_dict_is_flat_and_json_safe():
    r = EstimateResult("he", {"var_snp": (0.5, 0.1), "h2": (0.4, math.nan)},
                       diagnostics={"n": np.int64(5), "ok": np.bool_(True), "v": np.arange(3),
                                    "nested": {"x": 1.5}, "obj": object()},
                       timing={"total": 1.0}, messages=["hi"], versions={"numpy": "x"},
                       truth={"var_snp": 0.45}, raw=object())
    d = r.to_dict()
    json.dumps(d)
    assert d["method"] == "he"
    assert d["params.var_snp.estimate"] == 0.5 and d["params.var_snp.se"] == 0.1
    assert math.isnan(d["params.h2.se"])
    assert d["truth.var_snp"] == 0.45
    assert d["diagnostics.n"] == 5 and d["diagnostics.ok"] is True and d["diagnostics.v"] == [0, 1, 2]
    assert d["diagnostics.nested.x"] == 1.5 and "diagnostics.obj" not in d
    assert d["timing.total"] == 1.0 and d["versions.numpy"] == "x" and d["messages"] == ["hi"]
    assert not any(k.startswith("raw") for k in d)


def test_params_coerced_to_float_pairs():
    r = EstimateResult("m", {"a": (np.float32(1.0), None)})
    assert isinstance(r.params["a"][0], float) and math.isnan(r.params["a"][1])
    assert r.estimate("a") == 1.0 and math.isnan(r.se("a"))


def test_versions():
    v = versions()
    assert set(v) == {"popstatgensim", "numpy"} and v["numpy"] == np.__version__


def test_missing_falconer_raises_optional_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "falconer", None)
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        falconer("greml")


def test_versions_records_falconer_checkout():
    pytest.importorskip("falconer")
    v = versions(falconer=True)
    assert isinstance(v["falconer"], str) and v["falconer"]
