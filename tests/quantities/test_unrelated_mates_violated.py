"""``unrelated_mates_violated``: the ``Unrelated-mates`` assumption as it bears on one pair, on a
hand-built pedigree with a related couple in some pairs' ancestry and not in others'."""

from __future__ import annotations

import pytest

from popstatgensim import quantities as Q
from popstatgensim.population.pedigree import Pedigree

from population.figure_pedigrees import IBD_COUSINS, _ind, _spec

#: Grandparents GM, GF have the full siblings S1 and S2, who mate and have the full siblings c1,
#: c2 (an inbred pair). Z is an unrelated founder who mates c1: their children e1, e2 are full
#: siblings whose MRCA c1 is inbred. u is another child of c1 and Z; with the unrelated founder Y
#: it has the full siblings w1, w2, whose MRCAs (u and Y) are not inbred although u's parent c1
#: is: the related couple (S1, S2) lies above the parents of an MRCA. F1, F2 are unrelated
#: founders with the full siblings d1, d2.
RELATED_COUPLE = _spec([
    _ind("GM", 0), _ind("GF", 0), _ind("Z", 2), _ind("Y", 3), _ind("F1", 3), _ind("F2", 3),
    _ind("S1", 1, "GM", "GF"), _ind("S2", 1, "GM", "GF"),
    _ind("c1", 2, "S2", "S1"), _ind("c2", 2, "S2", "S1"),
    _ind("e1", 3, "Z", "c1"), _ind("e2", 3, "Z", "c1"), _ind("u", 3, "Z", "c1"),
    _ind("w1", 4, "u", "Y"), _ind("w2", 4, "u", "Y"),
    _ind("d1", 4, "F1", "F2"), _ind("d2", 4, "F1", "F2"),
])

PAIRS = {"sib_mating": ("c1", "c2"), "inbred_mrca": ("e1", "e2"),
         "couple_above_mrca_parents": ("w1", "w2"), "unrelated_parents": ("d1", "d2"),
         "unrelated_pair": ("GM", "Z")}


def _value(ped, var, pair, **opts):
    extra = "".join(f", {k}={v}" for k, v in opts.items())
    x, y = pair
    m = Q.measure(ped, f"mean({var}; pairs=all_pairs{extra})", ped.index([x, y]))
    assert m.n_units == 1 and m.se == 0 and m.se_method == "exact"
    return m.value


def test_registered():
    v = Q.VARIABLES["unrelated_mates_violated"]
    assert v.unit == "pair" and v.exact and "pedigree" in v.needs and v.doc


def test_related_couple_in_one_pairs_ancestry_and_not_in_another():
    ped = Pedigree.from_spec(RELATED_COUPLE)
    got = {k: _value(ped, "unrelated_mates_violated", p) for k, p in PAIRS.items()}
    assert got == {"sib_mating": 1, "inbred_mrca": 1, "couple_above_mrca_parents": 0,
                   "unrelated_parents": 0, "unrelated_pair": 0}
    # Max-MRCAs alone does not exclude the first two: it is the new variable that does
    assert [_value(ped, "max_mrcas_violated", PAIRS[k]) for k in PAIRS] == [0, 0, 0, 0, 0]
    # the document's consequence: |Cset| = 2 |MRCAs| holds exactly for the pairs not violated
    for k, p in PAIRS.items():
        ok = _value(ped, "n_cpaths", p) == 2 * _value(ped, "n_mrca", p)
        assert ok == (_value(ped, "unrelated_mates_violated", p) == 0), k
    # and the kinship formula of the well-behaved pedigree holds for those pairs only
    for k, p in PAIRS.items():
        if _value(ped, "n_mrca", p) == 0:
            continue
        formula = 0.25 * _value(ped, "n_cpaths", p) * 2.0 ** -_value(ped, "cpath_length", p)
        same = _value(ped, "Theta_hat", p) == pytest.approx(formula)
        assert same == (k in ("couple_above_mrca_parents", "unrelated_parents")), k


def test_method_counts_the_couples_of_the_window():
    ped = Pedigree.from_spec(RELATED_COUPLE)
    one = lambda x, y: ped.unrelated_mates(*ped.index([x, y]))      # noqa: E731
    assert one("c1", "c2") == {"n_couples": 2, "n_related": 1, "violated": True}
    assert one("e1", "e2") == {"n_couples": 2, "n_related": 1, "violated": True}
    assert one("w1", "w2") == {"n_couples": 2, "n_related": 0, "violated": False}
    assert one("GM", "Z") == {"n_couples": 0, "n_related": 0, "violated": False}


def test_base_generation_makes_earlier_individuals_founders():
    ped = Pedigree.from_spec(RELATED_COUPLE)
    v = lambda k, base: _value(ped, "unrelated_mates_violated", PAIRS[k], base_generation=base)  # noqa: E731
    assert v("sib_mating", 0) == 1             # S1, S2 are below the base: their GM, GF are seen
    assert v("sib_mating", 1) == 0             # S1, S2 are founders, so unrelated
    assert v("inbred_mrca", 0) == 1
    assert v("inbred_mrca", 1) == 0            # S1, S2 are founders, so the couple is unrelated
    assert v("inbred_mrca", 2) == 0            # c1 is a founder: its parents are not followed


def test_well_behaved_figure_pedigree_has_no_violation():
    ped = Pedigree.from_spec(IBD_COUSINS)
    assert _value(ped, "unrelated_mates_violated", ("i", "j")) == 0
