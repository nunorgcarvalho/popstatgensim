"""The ``component`` option and explicit empty labels (post-slice rulings 7 and 12)."""

from __future__ import annotations

import json
import math

import pytest

from popstatgensim import quantities as Q
from popstatgensim.quantities import grammar
from popstatgensim.checks.core.records import Measurement
from popstatgensim.population.pedigree import Pedigree

from .test_pedigree_vars import DOUBLE_HALF_COUSINS
from .test_quantities import _pop


@pytest.fixture(scope="module")
def pop():
    return _pop(n=300, sites=100, generations=3)


# -- component ---------------------------------------------------------------------------------

def test_component_is_an_official_option_with_a_label_value():
    assert grammar.OPTIONS["component"] == "label"
    q = Q.parse("estimator.greml(; trait=y, component=h2[snp])")
    assert q["component"] == "h2[snp]"
    assert Q.format(q) == "estimator.greml(; trait=y, component=h2[snp])"
    assert Q.parse(Q.format(q)) == q
    assert Q.parse({"stat": "estimator.greml", "args": [], "trait": "y", "component": "h2[snp]"}) == q
    assert Q.parse("f(; component='a b')")["component"] == "a b"


def test_component_selects_one_output_of_a_function():
    ped = Pedigree.from_spec(DOUBLE_HALF_COUSINS)
    cohort = ped.index(["i", "j"])
    whole = Q.measure(ped, "max_mrcas_violations", cohort)
    assert whole.index["name"] == "component"
    one = Q.measure(ped, "max_mrcas_violations(; component=no_shared_child)", cohort)
    assert one.index is None and one.value == 1 and one.n_units == 1 and one.se_method == "exact"
    assert one.id == "max_mrcas_violations(; component=no_shared_child)"
    assert one.value == dict(zip(whole.index["labels"], whole.value))["no_shared_child"]
    with pytest.raises(ValueError, match="no component 'nope'.*n_pairs"):
        Q.measure(ped, "max_mrcas_violations(; component=nope)", cohort)


def test_component_does_not_apply_to_a_statistic_or_a_single_output_function(pop):
    with pytest.raises(ValueError, match="selects one output of a function"):
        Q.measure(pop, "mean(y; component=a)")
    with pytest.raises(ValueError, match="has one output"):
        Q.measure(pop, "M_e(; component=a)")


def test_component_reaches_estimator_records():
    from popstatgensim.quantities.estimators import estimate_rows

    class Row:
        def __init__(self, name, est):
            self.name, self.estimate, self.se = name, est, 0.1
            self.param, self.label, self.traits = name.split("[")[0], "snp", ("y",)

    class Result:
        method, versions, truth = "greml", {}, {"h2[snp]": 0.5}
        diagnostics = {"n_used": 10, "records": {}}

        def table(self):
            return [Row("h2[snp]", 0.4), Row("var_e", 0.3)]

    q = Q.parse("estimator.greml(; trait=y)")
    rows = estimate_rows(Result(), id="g", quantity=q, on={"cohort": "s"})
    assert [r.id for r in rows] == ["g:h2[snp]", "g:var_e"]
    assert [r.quantity["component"] for r in rows] == ["h2[snp]", "var_e"]   # each names its own request
    (one,) = estimate_rows(Result(), id="g", quantity=Q.parse(rows[0].quantity), on={"cohort": "s"})
    assert one.id == "g" and one.value == 0.4 and one.quantity == rows[0].quantity
    assert one.provenance["truth"] == 0.5
    with pytest.raises(ValueError, match="no component 'h2'"):
        estimate_rows(Result(), id="g", quantity=Q.parse("estimator.greml(; component=h2)"))


# -- empty labels ------------------------------------------------------------------------------

def test_a_scalar_with_no_units_is_null_with_n_units_zero(pop):
    m = Q.measure(pop, "mean(y[mother])", pop.cohort(0))
    assert m.value is None and m.se is None and m.n_units == 0
    d = json.loads(json.dumps(m.to_dict()))
    assert d["value"] is None and d["n_units"] == 0
    assert Measurement.from_dict(d).value is None


def test_empty_count_stays_zero_but_undefined_values_are_null(pop):
    """A count over no units is a defined 0; a sum or mean over none is undefined: null."""
    last = pop.cohort(generations=[-1])
    m = Q.measure(pop, "count(; pairs=mates)", last)
    assert m.value == 0 and m.n_units == 0
    m = Q.measure(pop, "sum(y[i]; pairs=mates)", last)
    assert m.value is None and m.n_units == 0


def test_last_generation_pair_statistics_keep_their_place(pop):
    """Mates of the last generation have not mated: the label stays, with null and n_units 0."""
    m = Q.evaluate(pop, pop.cohort(generations=[0, 1, 2, 3]),
                   [{"id": "r", "quantity": "corr(y[i], y[j]; pairs=mates)",
                     "on": {"generation": "each"}}])[0]
    assert m.index == {"name": "generation", "labels": [0, 1, 2, 3]}
    assert m.value[-1] is None and m.se[-1] is None and m.n_units[-1] == 0
    assert all(isinstance(v, float) and math.isfinite(v) for v in m.value[:-1])
    assert all(n > 0 for n in m.n_units[:-1])
    json.dumps(m.to_dict(), allow_nan=False)          # strict JSON: no NaN anywhere


def test_nan_with_units_stays_a_nan_string(pop):
    """Numerically undefined with units present: NaN, serialized "nan" (not null)."""
    m = Q.measure(pop, "corr(y, y - y)", pop.cohort(generations=[-1]))        # zero variance
    assert m.n_units > 0 and math.isnan(m.value)
    assert m.to_dict()["value"] == "nan"


# -- dimensionless -----------------------------------------------------------------------------

def test_registered_functions_declare_whether_their_outputs_are_unitless():
    assert Q.FUNCTIONS["N_e"].dimensionless is False                     # the default
    unitless = {"T_mismatch", "x_perp_corr", "kappa", "kappa_theory", "kappa_realized", "estimator.ldsc_h2", "estimator.ldsc_rg",
                "parental_separation", "remating"}
    assert {n for n, f in Q.FUNCTIONS.items() if f.dimensionless} == unitless
    from popstatgensim.quantities.registry import quantity

    @quantity("test_unitless_fn", dimensionless=True)
    def _f(ctx, args):
        return None

    try:
        assert Q.FUNCTIONS["test_unitless_fn"].dimensionless is True
    finally:
        del Q.FUNCTIONS["test_unitless_fn"]
