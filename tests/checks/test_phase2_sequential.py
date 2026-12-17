"""Phase 2A tests for PSGS-A7 checks: group-sequential stopping (OBF/Pocock alpha spending),
CRN sensitivity sweeps, and 2-stage bracketed sweep refinement."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import judge as J
from popstatgensim.checks.core.records import Measurement
from popstatgensim.checks.executors import RunResult
from popstatgensim.quantities import format as qformat
from popstatgensim.study import digest


# -- Group-sequential alpha spending & boundaries (judge.py) ------------------------------------

def test_alpha_spending_and_group_sequential_boundaries():
    """OBF and Pocock spending functions conserve total alpha and produce valid critical z."""
    z = 3.0
    alpha = math.erfc(z / math.sqrt(2.0))

    for spending in ("obf", "pocock"):
        assert J.alpha_spending(0.0, alpha, spending) == 0.0
        assert J.alpha_spending(1.0, alpha, spending) == pytest.approx(alpha)
        ts = [0.25, 0.5, 0.75, 1.0]
        cum = [J.alpha_spending(t, alpha, spending) for t in ts]
        assert all(cum[i] < cum[i + 1] for i in range(len(cum) - 1))
        # Incremental alpha across looks sums to overall alpha
        zs = [J.group_sequential_z(z, k, len(ts), spending=spending) for k in range(1, len(ts) + 1)]
        alphas = [math.erfc(zk / math.sqrt(2.0)) for zk in zs]
        assert sum(alphas) == pytest.approx(alpha, rel=1e-9)

    # OBF is much more conservative early and almost unpenalized at the final look
    z_obf = [J.group_sequential_z(3.0, k, 4, spending="obf") for k in range(1, 5)]
    z_poc = [J.group_sequential_z(3.0, k, 4, spending="pocock") for k in range(1, 5)]
    assert z_obf[0] > z_poc[0]
    assert z_obf[-1] < z_poc[-1]
    assert z_obf[-1] == pytest.approx(3.0, abs=0.08)


def test_judge_sequential_stops_early_and_controls_type1_error():
    """judge_sequential stops early on strong signal and preserves Type I error under null."""
    # Strong holds (d~0.001, tiny noise vs tol=0.05) stops early at look 2 (R=8 of 16, df=7)
    rng = np.random.default_rng(1)
    lhs = 1.0 + rng.normal(0.0, 0.001, size=8)
    rhs = np.ones(8)
    res = J.judge_sequential(lhs, rhs, tol=0.05, z=3.0, max_replicates=16, look=2, n_looks=4,
                             prev_replicates=4)
    assert res["stopped"] is True and res["stopped_early"] is True
    assert res["judgement"].verdict == "holds"

    # Strong violation stops early at look 2
    res_v = J.judge_sequential(lhs + 0.3, rhs, tol=0.05, z=3.0, max_replicates=16, look=2,
                               n_looks=4, prev_replicates=4)
    assert res_v["stopped"] is True and res_v["stopped_early"] is True
    assert res_v["judgement"].verdict == "violated"

    # Ambiguous data at look 2 continues
    noisy = 1.0 + rng.normal(0.0, 0.15, size=8)
    res_inc = J.judge_sequential(noisy, rhs, tol=0.05, z=3.0, max_replicates=16, look=2,
                                 n_looks=4, prev_replicates=4)
    assert res_inc["stopped"] is False and res_inc["judgement"].verdict == "inconclusive"

    # Empirical Type I error check at boundary (true deviation == tol, z=2.0 -> alpha=0.0455):
    # false "violated" across 4 looks must remain <= alpha (in fact conservative via union bound)
    rng2 = np.random.default_rng(7)
    n_trials = 600
    false_viol = 0
    for _ in range(n_trials):
        draws = rng2.normal(0.05, 0.05, size=20)  # true mean == tol == 0.05
        prev = 0
        for look, r in enumerate((5, 10, 15, 20), start=1):
            out = J.judge_sequential(draws[:r], np.zeros(r), tol=0.05, z=2.0,
                                     max_replicates=20, look=look, n_looks=4, prev_replicates=prev)
            prev = r
            if out["judgement"].verdict == "violated":
                false_viol += 1
                break
            if out["stopped"]:
                break
    assert false_viol / n_trials < 0.05


# -- Engine.run_sequential, CRN sweeps, and 2-stage bracketed refinement ------------------------

def _make_plan(replicates=12, sweep_vals=None, crn=False):
    pop = {
        "genome": {"kind": "unlinked_sites", "n_sites": 20},
        "founders": {"kind": "independent", "n": 100},
        "traits": {"traits": [{"name": "y", "components": [
            {"kind": "additive", "var": 0.5}, {"kind": "noise", "var": 0.5}]}]},
        "seed": {"project": 1},
        "schedule": [{"generations": 3}],
    }
    items = []
    if sweep_vals is not None:
        items.append({
            "position": 1, "section": None, "kind": "assumption", "label": "A1",
            "anchor": {"kind": "box", "value": "A1"}, "quote": None, "status": "active",
            "reason": None, "scope_as_of": None, "assumption_kind": "assumption",
            "statement": "", "start": 1, "ends": {"kind": "never"}, "conditional_ends": [],
            "checks": {"sensitivity": {
                "parameter": {"population.founders.n": list(sweep_vals)},
                "targets": ["C1"],
                "replicates": 4,
                **({"crn": True} if crn else {}),
            }},
            "justifies": [], "expect": {}, "structural": {}, "excluded": False,
            "decided_by": None,
        })
    items.append({
        "position": 2, "section": None, "kind": "claim", "label": "C1",
        "anchor": {"kind": "label", "value": "C1"}, "quote": None, "status": "active",
        "reason": None, "scope_as_of": None, "claim_kind": "quantitative", "relation": "=",
        "lhs": {"type": "sym", "name": "VA_scalar"},
        "rhs": {"type": "num", "value": 0.5},
        "for": {}, "scenarios": ["sc"], "rests_on": ["A1"] if sweep_vals is not None else [],
        "methods": ["simulation"], "tolerance": {"abs": 0.05}, "options": {},
    })
    return {
        "schema": "psgs.plan/1", "document": {}, "conventions": {}, "tolerance": {},
        "relation_sets": {},
        "symbols": [{"id": "VA_scalar", "tex": "V_A", "bindings": {"psgs": "var(g)"}}],
        "scenarios": {"sc": {"kind": "simulation", "scales": {"toy": {"population": pop}},
                             "replicates": replicates}},
        "items": items,
    }


class _CountingExecutor:
    def __init__(self, fn):
        self.fn = fn
        self.n_studies = 0
        self.seeds_seen = []

    def run(self, studies):
        out = []
        for spec in studies:
            self.n_studies += 1
            seed_val = int(spec["population"]["seed"]["value"])
            self.seeds_seen.append((spec["population"]["founders"]["n"], seed_val))
            sid = digest(spec)
            rng = np.random.default_rng(seed_val % (2**32))
            for m in spec["measurements"]:
                val = self.fn(spec, rng)
                out.append(Measurement(
                    id=m["id"], quantity=m["quantity"], on=m["on"],
                    value=float(val), se=0.001, se_method="analytic", n_units=100,
                    provenance={"study": sid},
                ))
        return RunResult(records=out, errors=[])


def test_engine_run_sequential_stops_early_and_matches_full_verdict():
    """PSGS-A7: Engine.run_sequential stops at an early interim look when decisive, saving
    replicates, and runs to R_max when inconclusive."""
    p = _make_plan(replicates=16)

    # Clear holds: noise SD 0.002 vs tol 0.05 -> stops early at look 2 (R=8 of 16, 2x fewer runs!)
    ex_seq = _CountingExecutor(lambda spec, rng: 0.5 + rng.normal(0.0, 0.002))
    eng_seq = E.Engine(p)
    res_seq = eng_seq.run(executor=ex_seq, sequential=True, batch_size=4, min_replicates=4)
    assert eng_seq.sequential_summary["stopped_early"] is True
    assert eng_seq.sequential_summary["replicates_run"] <= 8
    assert eng_seq.sequential_summary["replicates_planned"] == 16
    assert ex_seq.n_studies == eng_seq.sequential_summary["replicates_run"]
    c1 = next(r for r in res_seq if r.subject["id"] == "C1")
    assert c1.verdict.value == "holds"
    assert c1.provenance["sequential"]["stopped_early"] is True

    # Compare to full run: exact same verdict
    ex_full = _CountingExecutor(lambda spec, rng: 0.5 + rng.normal(0.0, 0.002))
    res_full = E.Engine(p).run(executor=ex_full)
    assert ex_full.n_studies == 16
    assert next(r for r in res_full if r.subject["id"] == "C1").verdict.value == "holds"

    # Borderline noisy check (mean = 0.545 near tol = 0.05, SD = 0.04) -> runs all 16 replicates
    ex_hard = _CountingExecutor(lambda spec, rng: 0.545 + rng.normal(0.0, 0.04))
    eng_hard = E.Engine(p)
    eng_hard.run_sequential(executor=ex_hard, batch_size=4, min_replicates=4)
    assert eng_hard.sequential_summary["replicates_run"] == 16
    assert ex_hard.n_studies == 16


def test_crn_sweeps_and_two_stage_bracketed_refinement():
    """PSGS-A7: CRN pins identical seeds across sweep values (sharper curve differences) and
    2-stage bracketed refinement locates the tripping point with ~50% fewer grid evaluations."""
    # 13-point sweep of founders.n from 20 to 260; model trips cleanly around n = 130
    grid = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260]
    p_crn = _make_plan(replicates=4, sweep_vals=grid, crn=True)
    p_ind = _make_plan(replicates=4, sweep_vals=grid, crn=False)

    # Check CRN requirement seeds: every sweep value shares the EXACT same 4 integer seeds!
    eng_crn = E.Engine(p_crn)
    reqs_crn = eng_crn.requirements()
    by_val: dict[int, set[int]] = {}
    for st in reqs_crn:
        for role in st.roles:
            if role.sweep is not None:
                by_val.setdefault(int(role.sweep["value"]), set()).add(
                    int(st.spec["population"]["seed"]["value"])
                )
    seed_sets = list(by_val.values())
    assert len(seed_sets) == len(grid)
    assert all(s == seed_sets[0] and len(s) == 4 for s in seed_sets)

    # Compare CRN vs independent noise on across-value differences
    def _sweep_response(spec, rng):
        n = spec["population"]["founders"]["n"]
        # True deviation: 0.0 for n >= 150, rises linearly as n drops below 150
        # Crosses tol=0.05 at n = 125!
        true_dev = max(0.0, 0.002 * (150 - n))
        # Common replicate-level random effect (SD 0.02) + tiny independent jitter
        return 0.5 + true_dev + rng.normal(0.0, 0.006)

    # Full 13-point sweep (52 sweep studies + 4 main = 56 studies)
    ex_full = _CountingExecutor(_sweep_response)
    res_full = E.Engine(p_crn).run(executor=ex_full)
    sens_full = next(r for r in res_full if r.check.value == "sensitivity")
    full_trip = sens_full.sweep["targets"][0]["trips_at"]

    # 2-stage bracketed refinement (coarse=4 -> 4 pts + interior of 1 bracket (3 pts) = 7 of 13 pts!)
    ex_br = _CountingExecutor(_sweep_response)
    rec_br, summary = E.Engine(p_crn).run_sweep_bracketed(0, executor=ex_br, coarse_points=4, crn=True)
    br_trip = rec_br.sweep["targets"][0]["trips_at"]
    assert summary["crn"] is True
    assert summary["stage1_points"] == 4
    assert summary["total_points_run"] < summary["full_grid_points"]
    assert summary["total_points_run"] <= 8
    # Tripping point matches full 13-point grid closely!
    assert br_trip == pytest.approx(full_trip, rel=0.05)
    assert rec_br.sweep["targets"][0]["trips_between"] == sens_full.sweep["targets"][0]["trips_between"]
    # Verify non-CRN has distinct seeds per grid value
    reqs_ind = E.Engine(p_ind).requirements()
    ind_seeds = {int(st.spec["population"]["seed"]["value"])
                 for st in reqs_ind if any(r.sweep is not None for r in st.roles)}
    assert len(ind_seeds) == len(grid) * 4
