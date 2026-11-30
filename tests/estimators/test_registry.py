"""The estimator registry."""

import numpy as np
import pytest

from popstatgensim import estimators as est
from popstatgensim.estimators.registry import Registry


def test_builtins_registered():
    assert {"greml", "he", "prscs"} <= set(est.available())
    assert est.get("greml").requires == {"y": "phenotype", "grms": "grm"}
    assert est.get("prscs").requires == {"sumstats": "sumstats", "ld_blocks": "ld_blocks"}
    assert est.get("greml").dependencies == ("falconer",) and est.get("he").dependencies == ("falconer",)
    assert "eo_am" in est.available(installed=True)
    assert est.get("he").description.startswith("Haseman-Elston")


def test_private_registry_and_decorator():
    reg = Registry()

    @reg.register("mean", requires={"y": "phenotype"}, description="sample mean")
    def mean(y):
        return float(np.mean(y))

    assert reg.available() == ["mean"] and "mean" not in est.available()
    assert reg.run("mean", y=[1.0, 3.0]) == 2.0
    assert reg.get("mean").description == "sample mean"
    with pytest.raises(TypeError, match="needs inputs"):
        reg.run("mean")
    with pytest.raises(ValueError, match="already registered"):
        reg.register("mean", mean, requires={"y": "phenotype"})
    reg.register("mean", mean, requires={"y": "phenotype"}, replace=True)
    with pytest.raises(ValueError, match="unknown record kinds"):
        reg.register("bad", mean, requires={"y": "vcf"})
    with pytest.raises(KeyError, match="no estimator"):
        reg.get("nope")
    reg.register("needs_missing", mean, requires={}, dependencies=("no_such_module_xyz",))
    assert reg.available(installed=True) == ["mean"]


def test_run_builtin_by_name():
    pytest.importorskip("falconer")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 200))
    K = X @ X.T / 200
    y = rng.standard_normal(120)
    r = est.run("he", y=y, grms=[K], se="jackknife", n_blocks=20)
    assert r.method == "he" and "var[grm1]" in r.params
