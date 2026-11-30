"""Tests of traits/values.py."""

import numpy as np
import pytest

from popstatgensim.core import MissingDataError
from popstatgensim.population import Individuals
from popstatgensim.traits import TraitValues


def three_generations():
    """Founders 0-3 (F M F M); gen 1: 4..7 from (0,1) x2 and (2,3) x2; gen 2: 8, 9 from (4,5), (6,7)."""
    ind = Individuals()
    ind.append(sex=[0, 1, 0, 1], mother=[-1] * 4, father=[-1] * 4, union=-1, deme=0)
    ind.append(sex=[0, 1, 0, 1], mother=[0, 0, 2, 2], father=[1, 1, 3, 3], union=[0, 0, 1, 1], deme=0)
    ind.append(sex=[0, 1], mother=[4, 6], father=[5, 7], union=[2, 3], deme=0)
    return ind


def test_set_and_get():
    ind = three_generations()
    tv = TraitValues(ind)
    tv.set_generation("height", "additive", ind.generation_slice(0), [1.0, 2.0, 3.0, 4.0])
    tv.set_generation("height", None, 1, np.arange(4.0))  # int = generation index
    a = tv.get("height", "additive")
    assert a.dtype == np.float64 and a.shape == (10,)
    assert a[:4].tolist() == [1, 2, 3, 4] and np.isnan(a[4:]).all()
    y = tv.get("height")
    assert np.isnan(y[:4]).all() and y[4:8].tolist() == [0, 1, 2, 3] and np.isnan(y[8:]).all()
    assert tv.get("height", "additive", individuals=[3, 0]).tolist() == [4.0, 1.0]
    with pytest.raises(ValueError):
        a[0] = 9.0  # read-only view
    tv.set_generation("height", "additive", slice(0, 4), 0.5)  # overwrite, scalar broadcast
    assert tv.get("height", "additive", individuals=slice(0, 4)).tolist() == [0.5] * 4


def test_columns_grow_with_the_individual_table():
    ind = Individuals()
    ind.append(sex=[0, 1], mother=[-1, -1], father=[-1, -1], union=-1, deme=0)
    tv = TraitValues(ind)
    tv.set_generation("t", "c", 0, [1.0, 2.0])
    for g in range(1, 8):
        prev = ind.generation_slice(-1)
        k = 4 * g
        rows = ind.append(sex=np.arange(k) % 2, mother=np.full(k, prev.start),
                          father=np.full(k, prev.start + 1), union=0, deme=0)
        tv.set_generation("t", "c", rows, np.full(k, float(g)))
    vals = tv.get("t", "c")
    assert vals.shape == (ind.n,) and not np.isnan(vals).any()
    assert vals[ind.generation_slice(-1)].tolist() == [7.0] * 28
    assert tv._cols["t"]["c"].shape[0] < 2 * ind.n + 16


def test_relations():
    ind = three_generations()
    tv = TraitValues(ind)
    tv.set_generation("t", None, 0, [1.0, 3.0, 5.0, 7.0])
    tv.set_generation("t", None, 1, [10.0, 20.0, 30.0, 40.0])
    kids = ind.generation_slice(1)
    assert tv.get("t", individuals=kids, relation="mother").tolist() == [1, 1, 5, 5]
    assert tv.get("t", individuals=kids, relation="father").tolist() == [3, 3, 7, 7]
    assert tv.get("t", individuals=kids, relation="parents_mean").tolist() == [2, 2, 6, 6]
    everyone = tv.get("t", relation="parents_mean")
    assert everyone.shape == (10,) and np.isnan(everyone[:4]).all()  # founders: no parents
    assert everyone[8:].tolist() == [15.0, 35.0]
    # a parent whose value is undefined gives NaN
    tv.set_generation("u", "c", 0, [1.0, np.nan, 2.0, 3.0])
    assert np.isnan(tv.get("u", "c", individuals=[4], relation="parents_mean")[0])
    assert tv.get("u", "c", individuals=[4], relation="mother").tolist() == [1.0]
    with pytest.raises(ValueError, match="relation must be one of"):
        tv.get("t", relation="sibling")


def test_listing_and_missing():
    ind = three_generations()
    tv = TraitValues(ind)
    tv.set_generation("height", "additive", 0, np.zeros(4))
    tv.set_generation("height", "noise", 0, np.zeros(4))
    tv.set_generation("height", None, 0, np.zeros(4))
    tv.set_generation("bmi", "noise", 0, np.zeros(4))
    assert tv.traits() == ["height", "bmi"]
    assert tv.components("height") == ["additive", "noise"]
    assert tv.has("height") and tv.has("bmi", "noise") and not tv.has("bmi")
    with pytest.raises(MissingDataError, match="no values for trait 'weight'.*'height', 'bmi'"):
        tv.get("weight")
    with pytest.raises(MissingDataError, match="trait 'bmi' has no observed value"):
        tv.get("bmi")
    with pytest.raises(MissingDataError, match="trait 'height' has no component 'dominance'"):
        tv.get("height", "dominance")


def test_set_errors():
    ind = three_generations()
    tv = TraitValues(ind)
    with pytest.raises(ValueError, match=r"shape \(4,\)"):
        tv.set_generation("t", None, 0, np.zeros(3))
    with pytest.raises(ValueError, match="not a contiguous range"):
        tv.set_generation("t", None, slice(8, 12), np.zeros(4))
    with pytest.raises(IndexError):
        tv.set_generation("t", None, 5, np.zeros(4))
    with pytest.raises(TypeError, match="trait must be"):
        tv.set_generation("", None, 0, np.zeros(4))
