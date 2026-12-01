"""The judge's rules (checks.core.judge). Every rule has a test in which a wrong right side flips
the verdict (D-0022)."""

from __future__ import annotations

import numpy as np
import pytest

from popstatgensim.checks.core import judge as J



def reps(center, sd, n=20, seed=0):
    return np.random.default_rng(seed).normal(center, sd, n)


# -- tolerances ----------------------------------------------------------------------------------

def test_policy_defaults_and_overrides():
    p = J.tolerance_policy({"z": 2, "approx": {"rel": 0.1}})
    assert p["z"] == 2.0 and p["approx"] == {"rel": 0.1}
    assert p["exact"] == {"rel": 0.02} and p["zero"] == {"abs": 0.01}
    assert J.tolerance_policy({"zero": {"abs": 0.02}})["zero"] == {"abs": 0.02}
    with pytest.raises(J.JudgeError, match="unknown key"):
        J.tolerance_policy({"correlation": {"abs": 0.01}})          # the old name of `zero`
    with pytest.raises(J.JudgeError, match="unknown tolerance key"):
        J.tolerance_policy({"exact": {"relative": 0.02}})


def test_default_tolerance_by_relation_and_prediction():
    p = J.tolerance_policy(None)
    assert J.default_tolerance(p, "=", False) == {"rel": 0.02}
    assert J.default_tolerance(p, "≈", False) == {"rel": 0.05}
    assert J.default_tolerance(p, "=", True) == {"abs": 0.01}
    assert J.default_tolerance(p, "=", False, "self")["rel"] < 1e-6


def test_zero_band_applies_directly_to_a_dimensionless_left_side_only():
    p = J.tolerance_policy(None)
    assert J.resolve_tolerance(p, None, "=", True, dimensionless=True) == {"abs": 0.01}
    with pytest.raises(J.JudgeError, match="not dimensionless.*tolerance: \\{of"):
        J.resolve_tolerance(p, None, "=", True, dimensionless=False)
    # a scale: the band is zero.abs times the scale
    tol = J.resolve_tolerance(p, {"of": "var(y)"}, "=", True, dimensionless=False)
    assert tol == {"rel": 0.01, "of": "var(y)"}
    assert float(J.band(tol, 0.0, 3.0)) == pytest.approx(0.03)
    p2 = J.tolerance_policy({"zero": {"abs": 0.1}})                   # the plan's own zero
    tol = J.resolve_tolerance(p2, {"of": "var(y)"}, "=", True, dimensionless=False)
    assert float(J.band(tol, 0.0, 3.0)) == pytest.approx(0.3)
    # an entry's own tolerance is used as written; a lone scale on a nonzero target takes the policy rel
    assert J.resolve_tolerance(p, {"abs": 0.5}, "=", True, dimensionless=False) == {"abs": 0.5}
    assert J.resolve_tolerance(p, {"of": "x"}, "≈", False) == {"rel": 0.05, "of": "x"}
    assert J.resolve_tolerance(p, None, "=", False, dimensionless=False) == {"rel": 0.02}


def test_band_forms():
    assert J.band({"abs": 0.01}, 5.0) == pytest.approx(0.01)
    assert J.band({"rel": 0.02}, -5.0) == pytest.approx(0.1)
    assert J.band({"rel": 0.1, "of": "var(y)"}, 0.0, 2.0) == pytest.approx(0.2)
    assert J.band({"rel": 0.1, "abs": 0.5}, 1.0) == pytest.approx(0.5)
    np.testing.assert_allclose(J.band({"rel": 0.5}, np.array([1.0, -4.0])), [0.5, 2.0])


def test_bonferroni_widens():
    assert J.bonferroni_z(3.0, 1) == 3.0
    assert J.bonferroni_z(3.0, 10) > 3.5


# -- rule 1 and 2: deviation and three zones ------------------------------------------------------

def test_deviation_mean_and_replicate_se():
    d, s, R = J.deviation([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert (d, R) == (2.0, 3) and s == pytest.approx(1.0 / np.sqrt(3))
    assert J.deviation([1.0], [0.5], within_se=0.1) == (0.5, 0.1, 1)
    assert J.deviation([1.0], [0.5])[1] is None


def judge_scalar(lhs, rhs, tol, relation="=", z=3.0, **kw):
    d, s, R = J.deviation(lhs, rhs)
    return J.judge_interval(d, s, tol, z, relation, replicates=R, **kw)


def test_equality_holds_and_flips_with_a_wrong_rhs():
    lhs = reps(1.0, 0.01)
    assert judge_scalar(lhs, np.full(20, 1.0), 0.02).verdict == "holds"
    assert judge_scalar(lhs, np.full(20, 1.2), 0.02).verdict == "violated"


def test_approximation_same_rule():
    lhs = reps(0.5, 0.005)
    assert judge_scalar(lhs, np.full(20, 0.5), 0.025, "≈").verdict == "holds"
    assert judge_scalar(lhs, np.full(20, 0.6), 0.025, "≈").verdict == "violated"


def test_inconclusive_says_how_many_replicates():
    lhs = reps(0.0, 0.05, n=4)
    j = judge_scalar(lhs, np.zeros(4), 0.02)
    assert j.verdict == "inconclusive" and j.replicates_needed > 4
    more = reps(0.0, 0.05, n=j.replicates_needed * 2, seed=3)
    assert judge_scalar(more, np.zeros(more.size), 0.02).verdict in ("holds", "inconclusive")


def test_a_noisy_check_never_holds_by_agreeing_within_its_error():
    # within one standard error of 0 but the interval is wider than the band
    j = J.judge_interval(0.001, 0.05, 0.01, 3.0)
    assert j.verdict == "inconclusive"


def test_nonzero_deviation_flag():
    j = J.judge_interval(0.004, 0.0005, 0.01, 3.0)
    assert j.verdict == "holds" and "nonzero_deviation" in j.flags
    assert "nonzero_deviation" not in J.judge_interval(0.0001, 0.0005, 0.01, 3.0).flags


def test_no_standard_error_is_inconclusive():
    j = J.judge_interval(0.0, None, 0.01, 3.0)
    assert j.verdict == "inconclusive" and j.messages


def test_exact_quantities_have_zero_se():
    assert J.judge_interval(0.25 - 0.25, 0.0, 1e-9, 3.0).verdict == "holds"
    assert J.judge_interval(0.25 - 0.125, 0.0, 1e-9, 3.0).verdict == "violated"


# -- rule 3: sign and inequality ------------------------------------------------------------------

def test_greater_than_flips():
    lhs = reps(0.3, 0.01)
    assert judge_scalar(lhs, np.zeros(20), 0.0, ">").verdict == "holds"
    assert judge_scalar(lhs, np.full(20, 0.5), 0.0, ">").verdict == "violated"
    assert judge_scalar(lhs, np.zeros(20), 0.0, ">", minimum=0.5).verdict == "violated"


def test_less_than_flips():
    lhs = reps(-0.3, 0.01)
    assert judge_scalar(lhs, np.zeros(20), 0.0, "<").verdict == "holds"
    assert judge_scalar(lhs, np.full(20, -0.5), 0.0, "<").verdict == "violated"


def test_not_equal_flips():
    lhs = reps(0.3, 0.01)
    assert judge_scalar(lhs, np.zeros(20), 0.01, "!=").verdict == "holds"
    assert judge_scalar(lhs, np.full(20, 0.3), 0.05, "!=").verdict == "violated"


# -- rule 4: indexed sides ------------------------------------------------------------------------

def indexed(center, sd=0.005, n=10, labels=4, seed=1):
    rng = np.random.default_rng(seed)
    return np.asarray(center)[None, :] + rng.normal(0, sd, (n, labels))


def test_each_label_and_worst_verdict():
    rhs_true = np.array([0.2, 0.4, 0.6, 0.8])
    lhs = indexed(rhs_true)
    R = np.broadcast_to(rhs_true, lhs.shape)
    out = J.judge_indexed(lhs, R, [0, 1, 2, 3], relation="=", tolerance={"abs": 0.02}, z=3.0)
    assert out["verdict"] == "holds" and len(out["rows"]) == 4
    assert out["z"] > 3.0                                  # Bonferroni for 4 labels
    wrong = R.copy()
    wrong[:, 2] = 0.7
    out = J.judge_indexed(lhs, wrong, [0, 1, 2, 3], relation="=", tolerance={"abs": 0.02}, z=3.0)
    assert out["verdict"] == "violated"
    assert [r["verdict"] for r in out["rows"]].count("violated") == 1


def test_each_excluded_labels_are_information_only():
    rhs_true = np.array([0.2, 0.4, 0.6, 0.8])
    lhs = indexed(rhs_true)
    wrong = np.broadcast_to(rhs_true, lhs.shape).copy()
    wrong[:, 2] = 0.7
    out = J.judge_indexed(lhs, wrong, ["a", "b", "c", "d"], relation="=", tolerance={"abs": 0.02},
                          z=3.0, excluded=[False, False, True, False])
    assert out["verdict"] == "holds"
    assert "not_in_force" in out["rows"][2]["flags"] and out["rows"][2]["verdict"] == "violated"


def test_mean_aggregate_flips():
    lhs = indexed(np.array([0.1, 0.2, 0.3, 0.4]))
    good = np.broadcast_to([0.1, 0.2, 0.3, 0.4], lhs.shape)
    assert J.judge_indexed(lhs, good, list(range(4)), relation="=", tolerance={"rel": 0.05},
                           z=3.0, aggregate="mean")["verdict"] == "holds"
    bad = np.broadcast_to([0.2, 0.3, 0.4, 0.5], lhs.shape)
    assert J.judge_indexed(lhs, bad, list(range(4)), relation="=", tolerance={"rel": 0.05},
                           z=3.0, aggregate="mean")["verdict"] == "violated"


def test_rms_aggregate_flips():
    lhs = indexed(np.array([0.1, 0.2, 0.3, 0.4]), sd=0.001)
    good = np.broadcast_to([0.1, 0.2, 0.3, 0.4], lhs.shape)
    assert J.judge_indexed(lhs, good, list(range(4)), relation="=", tolerance={"abs": 0.01},
                           z=3.0, aggregate="rms")["verdict"] == "holds"
    bad = np.broadcast_to([0.1, 0.2, 0.5, 0.4], lhs.shape)
    assert J.judge_indexed(lhs, bad, list(range(4)), relation="=", tolerance={"abs": 0.01},
                           z=3.0, aggregate="rms")["verdict"] == "violated"


def test_regression_aggregate_flips():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, 200)
    rhs = np.broadcast_to(x, (8, 200))
    lhs = rhs + rng.normal(0, 0.02, (8, 200))
    out = J.judge_indexed(lhs, rhs, list(range(200)), relation="=", tolerance={"rel": 0.02},
                          z=3.0, aggregate="regression")
    assert out["verdict"] == "holds"
    out = J.judge_indexed(lhs, 1.2 * rhs, list(range(200)), relation="=", tolerance={"rel": 0.02},
                          z=3.0, aggregate="regression")
    assert out["verdict"] == "violated"
    assert out["summary"]["slope"]["verdict"] == "violated"


def test_regression_one_replicate_uses_ols_errors():
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 1, 500)
    y = x + rng.normal(0, 0.01, 500)
    out = J.judge_indexed(y, x, list(range(500)), relation="=", tolerance={"rel": 0.02}, z=3.0,
                          aggregate="regression")
    assert out["verdict"] == "holds"
    out = J.judge_indexed(y, x + 0.1, list(range(500)), relation="=", tolerance={"rel": 0.02},
                          z=3.0, aggregate="regression")
    assert out["verdict"] == "violated"


def test_unknown_aggregate():
    with pytest.raises(J.JudgeError):
        J.judge_indexed([[1.0, 2.0]], [[1.0, 2.0]], [0, 1], relation="=",
                        tolerance={"abs": 0.1}, z=3.0, aggregate="median")


# -- rule 5: coefficients (conditional claims) ----------------------------------------------------

def test_coefficients_flip():
    vals = {"slope": reps(1.0, 0.01, seed=2), "intercept": reps(0.0, 0.005, seed=3)}
    v, rows = J.judge_coefficients(vals, {"slope": 1.0, "intercept": 0.0},
                                   {"slope": 0.05, "intercept": 0.05}, 3.0)
    assert v == "holds" and len(rows) == 2
    v, _ = J.judge_coefficients(vals, {"slope": 1.3, "intercept": 0.0},
                                {"slope": 0.05, "intercept": 0.05}, 3.0)
    assert v == "violated"


# -- rule 6: sweeps -------------------------------------------------------------------------------

def pt(v, d, tol=0.01):
    return {"verdict": v, "deviation": d, "band": tol}


def test_tripping_point_interpolates_and_gives_margin():
    values = [25, 50, 100, 200, 400]
    pts = [pt("violated", 0.04), pt("violated", 0.02), pt("violated", 0.012),
           pt("holds", 0.005), pt("holds", 0.0025)]
    t = J.tripping_point(values, pts, own=400)
    assert t["trips_between"] == [200, 100] and t["tripped"]
    assert 100 < t["trips_at"] < 200
    assert t["margin"] == pytest.approx(400 / t["trips_at"])


def test_tripping_point_interpolates_the_driver_at_the_crossing():
    values = [25, 50, 100, 200, 400]
    drivers = [1 / (2 * v) for v in values]
    pts = [{**pt(v, d), "driver": x} for (v, d), x in zip(
        [("violated", 0.04), ("violated", 0.02), ("violated", 0.012), ("holds", 0.005),
         ("holds", 0.0025)], drivers)]
    t = J.tripping_point(values, pts, own=400)
    assert 1 / 400 < t["trips_at_driver"] < 1 / 200 and 1 / 400 < t["trips_at_driver"] < 1 / 100
    assert t["trips_at_driver"] == pytest.approx(1 / (2 * t["trips_at"]))   # driver = 1/(2 N) is log-linear
    no_driver = J.tripping_point(values, [pt(p["verdict"], p["deviation"]) for p in pts], own=400)
    assert no_driver["trips_at"] == pytest.approx(t["trips_at"]) and no_driver["trips_at_driver"] is None
    assert J.tripping_point([1, 2], [pt("holds", 0.0)] * 2)["trips_at_driver"] is None


def test_tripping_point_order_does_not_matter():
    values = [400, 25, 200, 100, 50]
    pts = [pt("holds", 0.0025), pt("violated", 0.04), pt("holds", 0.005),
           pt("violated", 0.012), pt("violated", 0.02)]
    assert J.tripping_point(values, pts, own=400)["trips_between"] == [200, 100]


def test_tripping_point_nothing_trips():
    t = J.tripping_point([1, 2, 3], [pt("holds", 0.0)] * 3, own=3)
    assert t["trips_between"] is None and "nothing trips" in t["message"]


def test_tripping_point_flips_when_the_target_is_wrong():
    good = J.tripping_point([1, 2, 3], [pt("holds", 0.0)] * 3)
    bad = J.tripping_point([1, 2, 3], [pt("holds", 0.0), pt("violated", 0.5), pt("violated", 0.9)])
    assert good["trips_between"] is None and bad["trips_between"] == [1, 2]


# -- rules 7 and 8: status and diagnosis ----------------------------------------------------------

def test_assumption_status_defaults_to_the_mode_the_evidence_implies():
    for s in ("holds", "by_construction", "assumed"):
        assert J.assumption_status(s) == "holds"
    assert J.assumption_status("violated") == "violated"
    assert J.assumption_status(None) == "not_evaluated"
    assert J.assumption_status("not_evaluated") == "not_evaluated"
    assert J.assumption_status("violated", ["not_run", "error"]) == "violated"   # nothing measured
    assert J.assumption_status(None, ["holds"]) == "holds"                      # no predicate: measured


def test_assumption_status_structural_mode():
    st = lambda s, d=(), sens=None: J.assumption_status(s, d, sens, "structural")   # noqa: E731
    assert st("holds", ["holds"]) == "holds"
    assert st("holds", ["violated"]) == "violated"
    assert st("by_construction", [], "violated") == "violated"                  # sensitivity
    assert st("violated", ["holds"]) == "violated"        # a measured holds never clears it
    assert st("violated", ["holds", "holds"]) == "violated"
    assert st("holds", ["inconclusive"]) == "holds"
    assert st("assumed", []) == "holds"
    assert st("not_evaluated", ["holds"]) == "not_evaluated"   # measured checks only corroborate
    assert st(None, ["holds"]) == "not_evaluated"
    assert st(None, ["violated"]) == "violated"


def test_assumption_status_measured_mode():
    me = lambda s, d=(), sens=None: J.assumption_status(s, d, sens, "measured")   # noqa: E731
    assert me("holds", ["violated"]) == "violated"
    assert me(None, ["holds", "violated", "inconclusive"]) == "violated"
    assert me("violated", ["holds"]) == "holds"           # the checks cover the whole statement
    assert me(None, ["holds", "holds"]) == "holds"
    assert me("holds", ["inconclusive"]) == "holds"       # the predicate is a guarantee
    assert me("assumed", ["inconclusive"]) == "holds"
    assert me("violated", ["inconclusive"]) == "inconclusive"
    assert me(None, ["inconclusive", "holds"]) == "inconclusive"
    assert me("violated", [], "inconclusive") == "inconclusive"
    assert me("violated", []) == "not_evaluated"
    assert me(None, []) == "not_evaluated"
    with pytest.raises(J.JudgeError):
        J.assumption_status("holds", [], None, "both")


def test_assumption_status_part_of_a_box_measured():
    # a derived check covering only part of the statement: the structural mode keeps its verdict
    # when the part holds, the measured mode takes the part as the whole.
    assert J.assumption_status("violated", ["holds"], None, "structural") == "violated"
    assert J.assumption_status("violated", ["holds"], None, "measured") == "holds"
    assert J.assumption_status("holds", ["holds"], None, "structural") == "holds"


def test_structural_measured_conflict():
    assert J.structural_measured_conflict("holds", ["violated"])
    assert J.structural_measured_conflict("by_construction", [], "violated")
    assert not J.structural_measured_conflict("violated", ["violated"])    # they agree
    assert not J.structural_measured_conflict("holds", ["holds", "inconclusive"])
    assert not J.structural_measured_conflict(None, ["violated"])


@pytest.mark.parametrize("verdict,statuses,expected,out", [
    ("holds", {"A": "holds", "B": "not_evaluated"}, {}, ("confirmed", [])),
    ("holds", {"A": "violated"}, {}, ("holds_despite", [])),
    ("violated", {"A": "violated"}, {}, ("explained", [])),
    ("violated", {"A": "violated"}, {"A": "violated"}, ("explained", ["expected"])),
    ("violated", {"A": "holds", "B": "inconclusive"}, {}, ("discrepancy", [])),
    ("inconclusive", {"A": "violated"}, {}, (None, [])),
])
def test_diagnosis_table(verdict, statuses, expected, out):
    assert J.diagnose(verdict, statuses, expected) == out


def test_a_sign_claim_needs_no_zero_scale():
    p = J.tolerance_policy(None)
    assert J.resolve_tolerance(p, None, ">", True, dimensionless=False) == {"abs": 0.01}
    with pytest.raises(J.JudgeError):
        J.resolve_tolerance(p, None, "!=", True, dimensionless=False)
