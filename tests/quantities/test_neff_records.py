"""N_eff in the measurement records: an RDR quantity row carries the fit's N_eff block, and
``estimator.gwas_neff`` gives one row per sumstats record. Both blocks are JSON (no NaN) and
simmgr's ``neff_record`` turns each into a ``simmgr.neff/1`` record."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers.populations import falconer_available, small_population

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.cohort.records import SumStats
from popstatgensim.estimators import _neff

needs_neff = pytest.mark.skipif(not (falconer_available() and _neff.available()),
                                reason="Falconer with fam_impute.neff is not installed")


@pytest.fixture(scope="module")
def neff_record():
    """``simmgr.neff.neff_record``, or None when simmgr is not importable (the tests then check
    the shape of the provenance block only)."""
    try:
        return importlib.import_module("simmgr.neff").neff_record
    except ImportError:
        pass
    for root in (os.environ.get("SIMMGR_SRC"), "/n/groups/price/nuno/simmgr"):
        if not root or not (Path(root) / "simmgr" / "neff.py").is_file():
            continue
        sys.path.insert(0, root)
        try:
            return importlib.import_module("simmgr.neff").neff_record
        except ImportError:
            continue
        finally:
            sys.path.remove(root)
            for name in [m for m in sys.modules if m == "simmgr" or m.startswith("simmgr.")]:
                del sys.modules[name]
    return None


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=200), psg.ParentalGenetic(var=0.2, n_causal=200),
               psg.Noise(var=0.4))
    p = small_population(n=400, sites=800, demes=1, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=31)
    return p.run(4)


@pytest.fixture(scope="module")
def sparse(pop):
    """The last two generations, the last fully genotyped and half of the one before."""
    c = pop.cohort(generations=[-2, -1])
    rng = np.random.default_rng(1)
    g = np.asarray(pop.individuals.generation)[c.idx]
    return c.where((g == g.max()) | (rng.random(c.n) < 0.5))


def _check_json(row):
    """The record is one canonical JSON line: no NaN anywhere."""
    return json.loads(json.dumps(row.to_dict(), allow_nan=False))


def _rdr_record(**args):
    return {"kind": "grm", "args": {"component": "rdr", **args}}


# -- RDR quantity rows ------------------------------------------------------------------------------

@needs_neff
@pytest.mark.parametrize("quantity", ["estimator.he", "estimator.greml"])
def test_imputed_rdr_row_carries_the_fit_neff(sparse, neff_record, quantity):
    rows = Q.evaluate(sparse.pop, sparse, [
        {"id": "rdr", "quantity": quantity,
         "args": {"trait": "z", "grms": [_rdr_record(imputed="falconer:best")]}}])
    imp = sparse.impute_parental("falconer:best")
    kept, _ = sparse.rdr_grms(imputed=imp)
    for m in rows:
        block = _check_json(m)["provenance"]["neff"]
        assert block["unit"] == "trio" and block["source"] == "a priori from theta_perp"
        assert block["available"] and block["ncomp"] == 3 and block["model"] == "null"
        assert block["N"] == pytest.approx(kept.n)
        # the imputation's own theta_perp, not 1: strictly less information than true parents
        assert 0 < block["Theta"] < kept.n
        assert set(block["neff"]) == {"v_o", "v_p", "c"} and block["neff"]["v_p"] > 0
        assert block["log"].startswith("N_eff (trio units, null)")
    if neff_record is not None:
        rec = neff_record(_check_json(rows[0]))
        assert rec["schema"] == "simmgr.neff/1" and rec["kind"] == "rdr" and rec["available"]
        assert rec["record_id"] == rows[0].id and rec["estimator"] == rows[0].provenance["estimator"]
        assert rec["neff_v_p"] == pytest.approx(rows[0].provenance["neff"]["neff"]["v_p"])
        assert rec["source"] == "a priori from theta_perp" and rec["ncomp"] == 3


@needs_neff
def test_true_parent_rdr_row_has_unit_theta(pop, neff_record):
    c = pop.cohort(generations=[-1])
    rows = Q.evaluate(pop, c, [
        {"id": "rdr", "quantity": "estimator.he", "args": {"trait": "z", "grms": [_rdr_record()]}}])
    blk = rows[0].provenance["neff"]
    assert blk["Theta"] == pytest.approx(blk["N"])            # theta_perp = 1 for every proband
    if neff_record is not None:
        assert neff_record(_check_json(rows[0]))["neff_v_p"] == pytest.approx(blk["neff"]["v_p"])


def test_other_estimator_rows_have_no_neff(pop):
    c = pop.cohort(generations=[-1])
    rows = Q.evaluate(pop, c, [{"id": "he", "quantity": "estimator.he",
                                "args": {"trait": "z", "grms": [{"kind": "grm"}]}}])
    assert rows and all("neff" not in r.provenance for r in rows)


# -- GWAS N_eff rows ---------------------------------------------------------------------------------

def _gwas_rows(pop, c, design):
    rec = {"kind": "sumstats", "args": {"trait": "z", "design": design}}
    return Q.evaluate(pop, c, [{"id": f"n_{design}", "quantity": "estimator.gwas_neff",
                                "args": {"sumstats": rec}}])


@needs_neff
def test_trio_gwas_row(pop, neff_record):
    c = pop.cohort(generations=[-2, -1])
    (m,) = _gwas_rows(pop, c, "trio")
    blk = _check_json(m)["provenance"]["neff"]
    assert m.provenance["estimator"] == "gwas_neff" and m.quantity["component"] == "n_eff[dir](z)"
    assert blk["design"] == "trio" and blk["estimator"] == "pooled_m1" and blk["N"] == m.n_units
    assert m.value == pytest.approx(blk["median"]["neff_dir"]) and m.se is None
    assert m.provenance["records"]["sumstats"][0]["digest"]
    if neff_record is not None:
        rec = neff_record(_check_json(m))
        assert rec["kind"] == "gwas" and rec["design"] == "trio" and rec["schema"] == "simmgr.neff/1"
        assert rec["neff_dir"] == pytest.approx(m.value) and rec["ratio"] == pytest.approx(blk["ratio"])


@needs_neff
def test_population_gwas_row_has_null_ratio(pop, neff_record):
    c = pop.cohort(generations=[-1])
    (m,) = _gwas_rows(pop, c, "population")
    blk = _check_json(m)["provenance"]["neff"]
    assert blk["design"] == "population" and blk["ratio"] is None and blk["qc_flag"] is False
    assert m.quantity["component"] == "n_eff[pop](z)"
    assert m.value == pytest.approx(blk["median"]["neff_pop"])
    if neff_record is not None:
        rec = neff_record(_check_json(m))
        assert rec["design"] == "population" and rec["ratio"] is None
        assert rec["neff_pop"] == pytest.approx(m.value)


@needs_neff
def test_sib_difference_gwas_row(pop):
    c = pop.cohort(generations=[-1])
    (m,) = _gwas_rows(pop, c, "sib_difference")
    blk = _check_json(m)["provenance"]["neff"]
    assert blk["design"] == "sib_difference" and blk["estimator"] == "sibdiff"
    assert m.quantity["component"] == "n_eff[dir](z)"


@needs_neff
def test_no_summary_is_a_clear_error(pop):
    c = pop.cohort(generations=[-1])
    from popstatgensim.core.errors import MissingDataError
    from popstatgensim.quantities.estimators import RecordStore, attach_records
    from popstatgensim.quantities.context import QuantityContext

    bare = c.gwas("z")
    bare.neff_summary = None
    store = RecordStore(pop, {"all": c}, {"ss": {"kind": "sumstats", "on": {"cohort": "all"},
                                                  "args": {"trait": "z"}}})
    store.put("ss", c.idx, bare)
    ctx = QuantityContext(pop, c)
    attach_records(ctx, store)
    with pytest.raises(MissingDataError, match="no N_eff summary"):
        Q.evaluate(pop, c, [{"quantity": "estimator.gwas_neff", "args": {"sumstats": "ss"}}],
                   context=ctx)


@needs_neff
def test_summary_survives_the_npz_and_is_dropped_by_subset(pop, tmp_path):
    c = pop.cohort(generations=[-1])
    ss = c.gwas("z")
    assert ss.neff_summary["ratio"] is None
    ss.save(tmp_path / "ss.npz")
    back = SumStats.load(tmp_path / "ss.npz")
    assert back.neff_summary == ss.neff_summary
    assert ss.subset(ss.site[:10]).neff_summary is None
    plain = c.gwas("z", design="population")
    plain.neff_summary = None
    plain.save(tmp_path / "plain.npz")
    assert SumStats.load(tmp_path / "plain.npz").neff_summary is None


def test_json_safe():
    got = _neff.json_safe({"a": float("nan"), "b": [np.float64(1.5), np.inf], "c": np.nan,
                           "d": np.array([1.0, np.nan]), "e": True, "f": "x", "g": np.int64(3)})
    assert got == {"a": None, "b": [1.5, None], "c": None, "d": [1.0, None], "e": True, "f": "x",
                   "g": 3}
    assert json.dumps(got, allow_nan=False)


@needs_neff
def test_study_sheet_gives_gwas_neff_rows_next_to_ldsc(neff_record):
    """A study names the sumstats record once; ``estimator.gwas_neff`` and the ldsc fit share it."""
    from popstatgensim.study import run_study

    study = run_study({
        "population": {
            "genome": {"kind": "uniform", "n_sites": 600, "n_chrom": 3, "morgans": 3.0},
            "founders": {"kind": "independent", "n": 300},
            "traits": {"traits": [{"name": "y", "components": [
                {"kind": "additive", "var": 0.5, "n_causal": 200}, {"kind": "noise", "var": 0.5}]}]},
            "seed": 5, "schedule": [{"generations": 2}]},
        "cohorts": {"latest": {"generations": [-1]}, "sample": {"from": "latest", "n": 250}},
        "records": {"ss": {"kind": "sumstats", "on": {"cohort": "sample"}, "args": {"trait": "y"}}},
        "measurements": [{"id": "gn", "quantity": "estimator.gwas_neff", "on": {"cohort": "sample"},
                          "args": {"sumstats": "ss"}}]})
    (m,) = study.measurements
    assert m.id == "gn:n_eff[pop](y)"
    assert study.records.n_built["sumstats"] == 1
    assert m.provenance["records"]["sumstats"][0]["name"] == "ss"
    line = json.dumps(m.to_dict(), allow_nan=False)
    assert json.loads(line)["provenance"]["neff"]["ratio"] is None
    if neff_record is not None:
        assert neff_record(json.loads(line))["neff_pop"] == pytest.approx(m.value)
