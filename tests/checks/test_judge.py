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


# -- the Student quantile (design 4.3, "The width of the interval") -----------------------------------

# R -> q at z = 3 (99.73% two-sided), to the design's precision. The design table prints 3.5 for
# R = 20; the exact quantile on 19 df is 3.447, so the table is pinned at 3.45 here.
QUANTILE_TABLE = [(2, 235.80, 1.0), (3, 19.21, 0.01), (5, 6.62, 0.01), (6, 5.51, 0.01),
                  (10, 4.09, 0.01), (20, 3.45, 0.01), (30, 3.28, 0.01), (100, 3.08, 0.01)]


@pytest.mark.parametrize("R, q, tol", QUANTILE_TABLE)
def test_student_quantile_at_z3_matches_the_design_table(R, q, tol):
    assert J.student_quantile(3.0, R - 1) == pytest.approx(q, abs=tol)


def test_student_quantile_closed_forms_and_limits():
    from math import erf, pi, sqrt, tan
    conf = erf(3 / sqrt(2))                                       # 0.9973 two-sided
    assert J.student_quantile(3.0, 1) == pytest.approx(tan(pi * conf / 2), rel=1e-6)
    assert J.student_quantile(3.0, 2) == pytest.approx(sqrt(2) * conf / sqrt(1 - conf ** 2), rel=1e-6)
    assert J.student_quantile(3.0, 2) == pytest.approx(19.2067, abs=5e-4)
    assert J.student_quantile(3.0, None) == 3.0 and J.student_quantile(3.0, 0) == 3.0
    assert J.student_quantile(3.0, 10 ** 6) == 3.0
    assert 3.0 < J.student_quantile(3.0, 2000) < 3.005           # decreasing to the normal limit
    qs = [J.student_quantile(3.0, df) for df in range(1, 40)]
    assert qs == sorted(qs, reverse=True)
    assert J.student_quantile(1.96, 4) == pytest.approx(2.776, abs=2e-3)   # the textbook 95% value


def test_bonferroni_first_then_the_quantile():
    zz = J.bonferroni_z(3.0, 5)
    assert J.student_quantile(zz, 4) > J.student_quantile(3.0, 4)
    j = J.judge_interval(0.0, 0.01, 0.1, zz, replicates=5)
    assert j.z == zz and j.q == pytest.approx(J.student_quantile(zz, 4)) and j.df == 4


def test_three_replicates_need_a_deviation_of_19_se_to_be_violated():
    # the interval is d +- q s, q = 19.2 on 2 df: 18 SE off is inconclusive, 21 SE off is violated
    base = np.array([-1.0, 0.0, 1.0])                              # mean 0, SE = 1/sqrt(3)
    se = 1 / np.sqrt(3)
    for off, verdict in ((15, "inconclusive"), (25, "violated")):
        j = judge_scalar(base + off * se, np.zeros(3), 0.01)
        assert j.verdict == verdict, off
        assert j.q == pytest.approx(19.2067, abs=1e-3) and j.df == 2
    assert "single_replicate" not in j.flags


def test_one_replicate_uses_z_and_is_flagged():
    j = J.judge_interval(0.0, 0.001, 0.01, 3.0, replicates=1, se_within=0.001)
    assert j.q == 3.0 and j.df is None and "single_replicate" in j.flags
    assert j.verdict == "holds" and j.se_within == 0.001 and j.row()["quantile"] == 3.0
    assert "single_replicate" not in J.judge_interval(0.0, 0.001, 0.01, 3.0, replicates=4).flags


def test_one_replicate_without_a_standard_error_is_inconclusive_and_flagged():
    j = J.judge_interval(0.5, None, 0.01, 3.0, replicates=1)
    assert j.verdict == "inconclusive" and j.se is None and "single_replicate" in j.flags
    assert J.judge_interval(0.5, 0.0, 0.01, 3.0, replicates=1).verdict == "violated"   # a stated 0 is exact


def test_replicates_needed_uses_the_quantile_of_the_proposed_count():
    d, s, R, tol, z = 0.0, 0.05 / np.sqrt(4), 4, 0.02, 3.0
    need = J.judge_interval(d, s, tol, z, replicates=R).replicates_needed
    s1 = s * np.sqrt(R)
    ok = lambda r: J.student_quantile(z, r - 1) * s1 / np.sqrt(r) < abs(tol - abs(d))
    assert ok(need) and not ok(need - 1) and need > R
    assert need > R * (z * s / tol) ** 2                           # more than the normal-z count


def test_the_ensemble_degrees_of_freedom_can_be_passed():
    a = J.judge_interval(0.0, 0.01, 0.1, 3.0, replicates=30, df=4)
    assert a.df == 4 and a.q == pytest.approx(J.student_quantile(3.0, 4))
    assert J.judge_interval(0.0, 0.01, 0.1, 3.0, replicates=30).df == 29


def test_se_within_is_reported_beside_the_spread_never_substituted():
    out = J.judge_indexed(np.array([[1.0, 2.0], [1.1, 2.1], [0.9, 1.9]]),
                          np.array([[1.0, 2.0]] * 3), ["a", "b"], relation="=",
                          tolerance={"abs": 0.5}, z=3.0, se_within=[0.01, 0.02])
    assert out["se_within"] == [0.01, 0.02] and [r["se_within"] for r in out["rows"]] == [0.01, 0.02]
    assert out["rows"][0]["se"] == pytest.approx(0.1 / np.sqrt(3)) and out["rows"][0]["df"] == 2
    assert "single_replicate" not in out["flags"]
    one = J.judge_indexed(np.array([1.0, 2.0]), np.array([1.0, 2.0]), ["a", "b"], relation="=",
                          tolerance={"abs": 0.5}, z=3.0, within_se=[0.01, 0.02])
    assert "single_replicate" in one["flags"] and one["rows"][1]["se"] == 0.02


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


# -- the incomplete beta function (scipy replaced a Python continued fraction) --------------------

def _betainc_continued_fraction(a, b, x):
    """The hand-written continued fraction (modified Lentz) that scipy's betainc replaced."""
    import math

    def cf(a, b, x):
        tiny = 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1.0 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 20000):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 / ((1.0 + aa * d) if abs(1.0 + aa * d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 / ((1.0 + aa * d) if abs(1.0 + aa * d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-15:
                break
        return h

    ln_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * cf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * cf(b, a, 1.0 - x) / b


def test_betainc_agrees_with_the_continued_fraction_to_1e_10_relative():
    """The Student tails the judge uses (a = df/2, b = 1/2). The old code is the reference; the
    tolerance is 1e-10 relative (plus 1e-300 absolute), far below any verdict threshold."""
    rng = np.random.default_rng(5)
    worst = 0.0
    for df in (1, 2, 3, 5, 10, 19, 50, 200, 1e3, 1e5):
        for x in rng.uniform(0.0, 1.0, 60):
            ref = _betainc_continued_fraction(df / 2.0, 0.5, float(x))
            new = J._betainc(df / 2.0, 0.5, float(x))
            worst = max(worst, abs(new - ref) / max(abs(ref), 1e-300))
    assert worst < 1e-10
    assert J._betainc(2.0, 0.5, 0.0) == 0.0 and J._betainc(2.0, 0.5, 1.0) == 1.0


def test_student_quantile_inverts_the_tail():
    import math
    for z in (1.0, 2.0, 3.0, 4.5):
        for df in (3, 7, 19, 100):
            q = J.student_quantile(z, df)
            assert abs(J._t_two_sided_tail(q, df) - math.erfc(z / math.sqrt(2.0))) < 1e-10
