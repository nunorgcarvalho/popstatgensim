"""Tests of population/individuals.py on small hand-built pedigrees."""

import numpy as np
import pytest

from popstatgensim.core import PedigreeError
from popstatgensim.population import Individuals, Unions


def small_pedigree():
    """Founders 0-5 (F M F M F M). Generation 1 from three unions plus one childless union.

    union 0: 0 x 1 -> offspring 6, 7, 8
    union 1: 2 x 3 -> offspring 9
    union 2: 0 x 3 (round 1) -> offspring 10   (maternal half sib of 6-8, paternal of 9)
    union 3: 4 x 5 (childless)
    """
    ind, uni = Individuals(), Unions()
    ind.append(sex=[0, 1, 0, 1, 0, 1], mother=[-1] * 6, father=[-1] * 6, union=-1, deme=0)
    rows = uni.append(mother=[0, 2, 0, 4], father=[1, 3, 3, 5], generation=1,
                      n_offspring=[3, 1, 1, 0], round=[0, 0, 1, 0])
    assert rows == slice(0, 4)
    ind.append(sex=[0, 1, 0, 1, 1], mother=[0, 0, 0, 2, 0], father=[1, 1, 1, 3, 3],
               union=[0, 0, 0, 1, 2], deme=[0, 0, 1, 1, 0])
    return ind, uni


def test_columns_dtypes_and_generations():
    ind, _ = small_pedigree()
    assert ind.n == len(ind) == 11 and ind.n_generations == 2
    assert ind.generation.tolist() == [0] * 6 + [1] * 5
    for name, dtype in [("generation", np.int32), ("sex", np.int8), ("mother", np.int64),
                        ("father", np.int64), ("union", np.int64), ("deme", np.int32)]:
        col = getattr(ind, name)
        assert col.dtype == dtype and col.shape == (11,) and col.flags.c_contiguous
    assert ind.generation_slice(0) == slice(0, 6)
    assert ind.generation_slice(1) == ind.generation_slice(-1) == slice(6, 11)
    assert ind.generation_slice(-2) == slice(0, 6)
    assert ind.generation_sizes.tolist() == [6, 5]
    with pytest.raises(IndexError, match="generation 2 does not exist"):
        ind.generation_slice(2)
    with pytest.raises(IndexError):
        ind.generation_slice(-3)


def test_views_are_read_only_and_survive_growth():
    ind = Individuals()
    ind.append(sex=[0, 1], mother=[-1, -1], father=[-1, -1], union=[-1, -1], deme=0)
    early = ind.sex
    with pytest.raises(ValueError):
        early[0] = 1
    for g in range(1, 12):  # sizes 2, 4, 6, ... force several reallocations
        prev = ind.generation_slice(-1)
        k = 2 * (g + 1)
        moms = np.full(k, prev.start)
        ind.append(sex=np.arange(k) % 2, mother=moms, father=moms + 1, union=np.zeros(k, int), deme=0)
    assert early.tolist() == [0, 1]  # stale view still correct for its rows
    assert ind.n == sum(2 * (g + 1) for g in range(12))
    capacity = ind._t._buf["sex"].shape[0]
    assert ind.n <= capacity < 2 * ind.n + 16  # doubling: amortized O(1) per row


@pytest.mark.parametrize("kwargs, message", [
    (dict(mother=[0, 99], father=[1, 1]), "1 mother indices are not existing individuals"),
    (dict(mother=[0, 1], father=[1, 1]), "every mother must be female"),
    (dict(mother=[0, 0], father=[2, 1]), "every father must be male"),
    (dict(mother=[0, -1], father=[1, -1]), "both parents are required"),
    (dict(mother=[0, 0], father=[1, 1], union=[0, -1]), "union must be >= 0"),
    (dict(mother=[0, 0], father=[1, 1], sex=[0, 2]), "sex must be 0 .female. or 1 .male."),
    (dict(mother=[0, 0, 0], father=[1, 1]), r"father must have shape \(3,\)|mother must have shape"),
    (dict(mother=[0.0, 0.0], father=[1, 1]), "mother must hold integers"),
    (dict(mother=[0, 0], father=[1, 1], deme=-1), "deme must be >= 0"),
])
def test_append_validation(kwargs, message):
    ind = Individuals()
    ind.append(sex=[0, 1, 0], mother=[-1] * 3, father=[-1] * 3, union=[-1] * 3, deme=0)
    args = dict(sex=[0, 1], union=[0, 0], deme=0) | kwargs
    with pytest.raises(PedigreeError, match=message):
        ind.append(**args)
    assert ind.n == 3 and ind.n_generations == 1  # nothing appended


def test_founder_rules():
    ind = Individuals()
    with pytest.raises(PedigreeError, match="founders .* must have mother = -1"):
        ind.append(sex=[0], mother=[0], father=[-1], union=[-1], deme=0)
    with pytest.raises(PedigreeError, match="at least one individual"):
        ind.append(sex=[], mother=[], father=[], union=[], deme=0)


def test_attrs_alignment_and_fill():
    ind, _ = small_pedigree()
    ind.add_attr("x", np.linspace(0, 1, 5), generation=1)  # new float column: NaN before
    ind.add_attr("household", np.arange(5), generation=-1)  # new int column: -1 before
    assert np.isnan(ind.attrs["x"][:6]).all() and ind.attrs["x"][6:].tolist() == [0, 0.25, 0.5, 0.75, 1]
    assert ind.attrs["household"].tolist() == [-1] * 6 + [0, 1, 2, 3, 4]
    # a later append that omits them fills NaN / -1; a new one passed to append back-fills
    ind.append(sex=[0, 1], mother=[6, 8], father=[7, 9], union=[0, 1], deme=0, attrs={"y": [1.0, 2.0]})
    assert len(ind.attrs["x"]) == len(ind.attrs["y"]) == ind.n == 13
    assert np.isnan(ind.attrs["x"][-2:]).all() and ind.attrs["household"][-2:].tolist() == [-1, -1]
    assert np.isnan(ind.attrs["y"][:11]).all() and ind.attrs["y"][-2:].tolist() == [1.0, 2.0]
    ind.add_attr("x", 5.0, generation=0)  # update existing rows of one generation
    assert (ind.attrs["x"][:6] == 5.0).all()
    with pytest.raises(ValueError):
        ind.attrs["x"][0] = 1.0


def test_attr_errors():
    ind, _ = small_pedigree()
    with pytest.raises(PedigreeError, match="cannot mark .* missing"):
        ind.add_attr("flag", np.ones(5, bool), generation=1)
    ind.add_attr("flag", np.ones(11, bool))  # all rows: fine
    with pytest.raises(PedigreeError, match="'flag' has no missing value"):
        ind.append(sex=[0], mother=[6], father=[7], union=[0], deme=0)
    with pytest.raises(PedigreeError, match="shadow a core column"):
        ind.add_attr("sex", np.zeros(11))
    ind.add_attr("count", np.zeros(11, np.int64))
    with pytest.raises(PedigreeError, match="cannot store float64"):
        ind.add_attr("count", np.full(11, 0.5))
    with pytest.raises(PedigreeError, match=r"shape \(5,\)"):
        ind.add_attr("z", np.zeros(4), generation=1)


def test_parents_and_offspring_counts():
    ind, _ = small_pedigree()
    p = ind.parents_of([6, 9, 10, 0])
    assert p.dtype == np.int64 and p.shape == (4, 2)
    assert p.tolist() == [[0, 1], [2, 3], [0, 3], [-1, -1]]
    assert ind.parents_of(slice(6, 8)).tolist() == [[0, 1], [0, 1]]
    mask = np.zeros(11, bool)
    mask[10] = True
    assert ind.parents_of(mask).tolist() == [[0, 3]]
    with pytest.raises(IndexError, match="out of range"):
        ind.parents_of([11])
    assert ind.offspring_counts().tolist() == [4, 3, 1, 2, 0, 0] + [0] * 5


def test_family_labels():
    ind, _ = small_pedigree()
    sib, mat, pat = ind.sibship_ids(1), ind.maternal_ids(1), ind.paternal_ids(-1)
    # individuals 6..10 have parents (0,1) (0,1) (0,1) (2,3) (0,3)
    assert sib.tolist() == [0, 0, 0, 2, 1]
    assert mat.tolist() == [0, 0, 0, 1, 0]
    assert pat.tolist() == [0, 0, 0, 1, 1]
    for labels in (sib, mat, pat):
        assert labels.dtype == np.int64
    assert ind.sibship_ids(0).tolist() == list(range(6))  # founders: singletons


def test_unions_columns_round_and_childless():
    _, uni = small_pedigree()
    assert uni.n == len(uni) == 4
    assert uni.round.tolist() == [0, 0, 1, 0] and uni.round.dtype == np.int32
    assert uni.n_offspring.tolist() == [3, 1, 1, 0]
    assert uni.generation.dtype == np.int32 and uni.mother.dtype == np.int64
    more = uni.append(mother=[6], father=[7], generation=2, n_offspring=[0])
    assert more == slice(4, 5) and uni.round[-1] == 0  # round defaults to 0


def test_unions_validate():
    ind, uni = small_pedigree()
    uni.validate(ind)
    bad = Unions()
    bad.append(mother=[0, 2, 0, 4], father=[1, 3, 3, 5], generation=1, n_offspring=[2, 1, 1, 0])
    with pytest.raises(PedigreeError, match="1 unions record n_offspring"):
        bad.validate(ind)
    swapped = Unions()
    swapped.append(mother=[0, 2, 0, 4], father=[1, 3, 1, 5], generation=1, n_offspring=[3, 1, 1, 0])
    with pytest.raises(PedigreeError, match="differ from their union's"):
        swapped.validate(ind)
    wrong_sex = Unions()
    wrong_sex.append(mother=[1], father=[0], generation=1, n_offspring=[0])
    with pytest.raises(PedigreeError, match="female mother"):
        wrong_sex.validate(ind)
    with pytest.raises(PedigreeError, match="generation must be >= 1"):
        Unions().append(mother=[0], father=[1], generation=0, n_offspring=[1])
    with pytest.raises(PedigreeError, match="round must be >= 0"):
        Unions().append(mother=[0], father=[1], generation=1, n_offspring=[1], round=-1)
