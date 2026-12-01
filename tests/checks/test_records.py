import json

import numpy as np
import pytest

from popstatgensim.checks.core.records import (
    CheckResult, Diagnosis, Estimate, Measurement, MeasurementError, Verdict, from_json, to_json,
)

MEAS = {
    "schema": "psgs.measurement/1", "id": "rho_y",
    "quantity": {"stat": "corr", "args": ["y[i]", "y[j]"], "pairs": "mates"},
    "on": {"generation": "each"}, "index": {"name": "generation", "labels": [3, 4, 5]},
    "value": [0.398, 0.401, 0.396], "se": [0.006, 0.006, 0.006], "se_method": "jackknife",
    "n_units": [10000, 10000, 10000], "n_groups": None, "sidecar": None,
    "provenance": {"node": "a1b2", "replicate": 0, "tool": "popstatgensim 0.9.0"},
}

RESULT = {
    "schema": "psgs.check_result/1", "subject": {"type": "claim", "id": "eq:rhog-t"},
    "check": "derived", "method": "simulation", "scenario": "am_from_rm", "profile": "full",
    "relation": "=", "min": None, "verdict": "holds", "flags": ["nonzero_deviation"], "diagnosis": "confirmed",
    "lhs": 0.2391, "rhs": 0.2402, "deviation": -0.0011, "se": 0.0003, "z": -3.7,
    "tolerance": {"abs": 0.005}, "band": 0.005, "confidence_z": 3.0,
    "quantile": 5.5, "df": 5, "se_within": 0.0004, "replicates": 6,
    "reverse_slope": None, "slope_product": None,
    "replicates_needed": None, "error_scale": None, "because": [], "sweep": None,
    "in_force": ["Additive-phenotype"], "rests_on": {"GE-indep-within": "holds"},
    "table": [], "figure": {"kind": "series", "data": []}, "messages": [], "reason": None,
    "provenance": {"nodes": ["a1b2"], "tool": "popstatgensim 0.9.0"},
}


def test_measurement_round_trip():
    m = Measurement.from_dict(MEAS)
    assert m.to_dict() == MEAS
    assert from_json(to_json(m)).to_dict() == MEAS
    assert m.estimate.se == [0.006, 0.006, 0.006]


def test_result_round_trip_and_enums():
    r = CheckResult.from_dict(RESULT)
    assert r.verdict is Verdict.HOLDS and r.diagnosis is Diagnosis.CONFIRMED
    assert r.to_dict() == RESULT
    assert from_json(to_json(r)).to_dict() == RESULT
    json.loads(to_json(r))  # strict JSON


def test_numpy_and_nonfinite_values_serialize():
    m = Measurement(id="v", quantity={"stat": "var"}, value=np.array([1.0, np.nan]), se=np.float64(0.5),
                    n_units=np.int64(7))
    d = json.loads(to_json(m))
    assert d["value"] == [1.0, "nan"] and d["se"] == 0.5 and d["n_units"] == 7
    assert np.isnan(float(d["value"][1]))
    e = Estimate(value=np.float32(0.25))
    assert Estimate.from_dict(e.to_dict()) == e


@pytest.mark.parametrize("change", [
    {"verdict": "maybe"}, {"method": "magic"}, {"check": "x"}, {"diagnosis": "bad"},
    {"subject": {"type": "claim"}}, {"verdict": "not_applicable"}, {"bogus": 1}, {"schema": "psgs.check_result/9"},
])
def test_result_rejects_bad_input(change):
    with pytest.raises(ValueError):
        CheckResult.from_dict({**RESULT, **change})


def test_not_applicable_with_reason():
    r = CheckResult.from_dict({**RESULT, "verdict": "not_applicable", "reason": "no pathmgr binding"})
    assert CheckResult.from_dict(r.to_dict()) == r


def test_unknown_schema_and_keys():
    with pytest.raises(ValueError):
        from_json(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError):
        Measurement.from_dict({**MEAS, "oops": 1})


def test_result_has_because_band_error_scale_replicates_needed_and_sweep():
    sweep = {"parameter": {"population.founders.n": [50, 100]}, "driver": "1/(2*N_e)", "own": 400,
             "targets": [{"id": "A.derived[0]", "own_verdict": "holds", "trips_between": [100, 50],
                          "trips_at": 80.0, "trips_at_driver": 0.0063, "margin": 5.0,
                          "curve": [{"value": 50, "driver": 0.01, "deviation": 0.02, "se": 0.001,
                                     "verdict": "violated"}]}]}
    d = {**RESULT, "verdict": "inconclusive", "diagnosis": None, "band": [0.01, 0.02],
         "replicates_needed": 12, "error_scale": 0.0013, "because": [{"path": "a.b", "reason": "x"}],
         "sweep": sweep}
    r = CheckResult.from_dict(d)
    assert r.to_dict() == d and from_json(to_json(r)).to_dict() == d


def test_measurement_error_line_round_trips_and_is_told_apart_from_a_record():
    e = MeasurementError(study="ab" * 32, id="0123456789abcdef", error="no haplotypes were kept")
    d = e.to_dict()
    assert d == {"schema": "psgs.measurement_error/1", "study": "ab" * 32, "id": "0123456789abcdef",
                 "error": "no haplotypes were kept"}
    assert from_json(to_json(e)) == e
    with pytest.raises(ValueError):
        MeasurementError.from_dict({**d, "extra": 1})
    with pytest.raises(ValueError):
        MeasurementError.from_dict({**d, "schema": "psgs.measurement_error/9"})
