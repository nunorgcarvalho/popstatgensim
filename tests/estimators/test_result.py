"""EstimateResult: construction from a Falconer-style record, compare(), to_dict()."""

import json
import math
import sys
from typing import NamedTuple

import numpy as np
import pytest

from popstatgensim.core.errors import OptionalDependencyError
from popstatgensim.estimators import Estimate, EstimateResult, estimate_name, versions
from popstatgensim.estimators._falconer import falconer


class _Row(NamedTuple):
    """Falconer's Estimate row."""
    name: str
    estimate: float
    se: float
    param: str
    label: object
    traits: tuple


class _FakeRecord:
    """Duck-typed stand-in for falconer.results.Result."""

    def __init__(self, rows):
        self._rows = rows
        self.messages = ["line 1"]
        self.timing = {"fit": 0.5}
        self.diagnostics = {"converged": True, "nested": {"a": 1}}

    def table(self):
        return [_Row(estimate_name(p, l, t), e, s, p, l, t) for p, l, t, e, s in self._rows]


def test_estimate_name():
    assert estimate_name("h2") == "h2"
    assert estimate_name("var", "snp") == "var[snp]"
    assert estimate_name("rg", "snp", ("a", "b")) == "rg[snp](a,b)"
    assert estimate_name("var_e", None, "y1") == "var_e(y1)"
    e = Estimate.of("h2", "a.b c", ("t",), np.float32(0.5))
    assert e.name == "h2[a.b c](t)" and e.traits == ("t",) and math.isnan(e.se)


def test_from_falconer_keeps_structured_rows():
    rec = _FakeRecord([("var", "snp", (), 0.4, 0.1), ("var_e", None, (), 0.6, 0.1),
                       ("h2", "snp", (), 0.4, 0.1), ("h2", None, (), 0.4, math.nan)])
    r = EstimateResult.from_falconer(rec, "greml", truth={"var[snp]": 0.5}, diagnostics={"extra": 2})
    assert list(r.params) == ["var[snp]", "var_e", "h2[snp]", "h2"]
    assert r.params["var[snp]"] == (0.4, 0.1)
    assert r.messages == ["line 1"] and r.timing == {"fit": 0.5}
    assert r.diagnostics["converged"] is True and r.diagnostics["extra"] == 2
    assert r.raw is rec and r.truth == {"var[snp]": 0.5}
    assert set(r.versions) >= {"popstatgensim", "numpy", "falconer"}
    e = r.get("h2", "snp")
    assert (e.name, e.param, e.label, e.traits, e.estimate) == ("h2[snp]", "h2", "snp", (), 0.4)
    assert r.get("h2").name == "h2" and r.get("var_e").estimate == 0.6
    with pytest.raises(KeyError, match=r"h2\[nope\].*var\[snp\]"):
        r.get("h2", "nope")
    r2 = EstimateResult.from_falconer(rec, "x", rows=[Estimate.of("phi", "chr1", (), 1e-3)])
    assert list(r2.params) == ["phi[chr1]"]
    dup = _FakeRecord([("var", "a", (), 1, 1), ("var", "a", (), 2, 1)])
    with pytest.raises(ValueError, match="both named"):
        EstimateResult.from_falconer(dup, "x")


def test_labels_are_any_string_and_get_by_parts():
    """Labels with dots, underscores or the names of other quantities stay apart."""
    rows = [Estimate.of("var", "e", (), 1.0, 0.1), Estimate.of("var_e", None, (), 2.0, 0.1),
            Estimate.of("h2", "liab", (), 0.3, 0.1), Estimate.of("h2_liab", None, (), 0.4, 0.1),
            Estimate.of("rg", "a.b", ("t 1", "t2"), 0.5, 0.1), Estimate.of("rg", "a", ("b.t 1", "t2"), 0.6, 0.1)]
    r = EstimateResult("greml", rows)
    assert r.get("var", "e").estimate == 1.0 and r.get("var_e").estimate == 2.0
    assert r.get("h2", "liab").estimate == 0.3 and r.get("h2_liab").estimate == 0.4
    assert r.get("rg", "a.b", ("t 1", "t2")).estimate == 0.5
    assert r.get("rg", "a", ("b.t 1", "t2")).estimate == 0.6
    assert [e.name for e in r.table()] == list(r.params)
    # a dict makes unlabelled quantities; names added later are too
    d = EstimateResult("m", {"theta": (0.1, 0.01)})
    assert d.get("theta").estimate == 0.1 and d.table()[0].label is None
    d.params["extra"] = (1.0, math.nan)
    assert d.get("extra").estimate == 1.0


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
    r = EstimateResult("he", [Estimate.of("var", "snp", (), 0.5, 0.1), Estimate.of("h2", None, (), 0.4)],
                       diagnostics={"n": np.int64(5), "ok": np.bool_(True), "v": np.arange(3),
                                    "nested": {"x": 1.5}, "obj": object()},
                       timing={"total": 1.0}, messages=["hi"], versions={"numpy": "x"},
                       truth={"var[snp]": 0.45}, raw=object())
    d = r.to_dict()
    json.dumps(d)
    assert d["method"] == "he"
    assert d["params.var[snp].estimate"] == 0.5 and d["params.var[snp].se"] == 0.1
    assert (d["params.var[snp].param"], d["params.var[snp].label"], d["params.var[snp].traits"]) == ("var", "snp", [])
    assert math.isnan(d["params.h2.se"]) and "params.h2.label" not in d
    assert d["truth.var[snp]"] == 0.45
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
