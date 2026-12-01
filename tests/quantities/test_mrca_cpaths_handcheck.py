"""A hand check of the Max-MRCAs and coalescence-path variables on one small pedigree, against the
writeup's definitions (psgw v2: box Max-MRCAs; eq:possible-cpaths-ind; eq:kinship-cpaths), before
the toy run's Max-MRCAs fraction is read. Every expected number below is counted by hand from the
pedigree drawn in `_pedigree`, not computed by the code under test."""

from __future__ import annotations

import pytest

from popstatgensim.population.pedigree import Pedigree
from popstatgensim.quantities import measure

#   generation 0:  A B C D E F                      (founders)
#   generation 1:  s1 = A x B, s2 = A x B           (full siblings)
#                  h1 = A x C                       (half sibling of s1 and s2, through A)
#                  u1 = D x E, u2 = D x E           (full siblings)
#                  w  = F x (none)                  (unrelated to the rest)
#   generation 2:  c1 = s1 x u1, c2 = s2 x u2       (double first cousins: four MRCAs)
#                  n1 = s1 x u2                     (half sibling of c1 through s1, and the
#                                                    fathers u1, u2 are full siblings)
#                  k1 = h1 x w                      (half first cousin of c1, through A)
ROWS = [("A", 0, None, None), ("B", 0, None, None), ("C", 0, None, None), ("D", 0, None, None),
        ("E", 0, None, None), ("F", 0, None, None),
        ("s1", 1, "A", "B"), ("s2", 1, "A", "B"), ("h1", 1, "A", "C"),
        ("u1", 1, "D", "E"), ("u2", 1, "D", "E"), ("w", 1, "F", None),
        ("c1", 2, "s1", "u1"), ("c2", 2, "s2", "u2"), ("n1", 2, "s1", "u2"), ("k1", 2, "h1", "w")]


def _pedigree():
    return Pedigree.from_spec({"schema": "psgs.pedigree/1", "individuals": [
        {"id": k, "generation": g, **({"mother": m} if m else {}), **({"father": f} if f else {})}
        for k, g, m, f in ROWS]})


PED = _pedigree()


def var(name, x, y):
    return measure(PED, f"mean({name}; pairs=all_pairs)", PED.index([x, y])).value


# (pair, n_mrca, violated clause or None, n_cpaths, kinship), all counted by hand:
#  - full siblings: MRCAs {A, B}, each a child of both; paths A->s1/A->s2 from A's two alleles on
#    the maternal sides and B's on the paternal: 2 + 2 = 4, each of length 2: kinship 4/4/4 = 1/4;
#  - half siblings s1, h1: MRCA {A}; 2 paths of length 2 (A's two alleles): 1/8;
#  - parent and offspring A, s1: MRCA {A} (lineal); A's m and p alleles each to s1's maternal
#    allele, length 1: 2 paths, kinship 2 * (1/2) / 4 = 1/4;
#  - double first cousins: four MRCAs (A, B, D, E): clause 1 broken; 4 paths of length 4 through
#    A and B on the maternal sides, 4 through D and E on the paternal: 8 / 16 / 4 = 1/8;
#  - c1, n1 (half siblings through s1 whose fathers are full siblings): MRCA {s1} at generation 1,
#    and D, E are common ancestors that are not ancestors of s1: clause 3 broken; 2 paths of
#    length 2 from s1's alleles (paths through A or B would share s1's allele, so they are not
#    possible coalescence paths) and 4 of length 4 through D and E: (2/4 + 4/16) / 4 = 3/16;
#  - half first cousins c1, k1: MRCA {A}; A's two alleles, length 4: 2 / 16 / 4 = 1/32;
#  - unrelated c1, w: none.
CASES = [
    (("s1", "s2"), 2, None, 4, 1 / 4),
    (("s1", "h1"), 1, None, 2, 1 / 8),
    (("A", "s1"), 1, None, 2, 1 / 4),
    (("c1", "c2"), 4, "more_than_two", 8, 1 / 8),
    (("c1", "n1"), 1, "stray_ancestor", 6, 3 / 16),
    (("c1", "k1"), 1, None, 2, 1 / 32),
    (("c1", "w"), 0, None, 0, 0.0),
]


@pytest.mark.parametrize("pair, n_mrca, clause, n_cpaths, kinship", CASES)
def test_mrcas_and_coalescence_paths_count_what_the_writeup_defines(pair, n_mrca, clause, n_cpaths, kinship):
    x, y = pair
    assert var("n_mrca", x, y) == n_mrca
    assert var("max_mrcas_violated", x, y) == (0 if clause is None else 1)
    out = PED.max_mrcas(*PED.index([x, y]))
    flagged = [k for k in ("more_than_two", "no_shared_child", "stray_ancestor") if out[k]]
    assert flagged == ([] if clause is None else [clause])
    assert var("n_cpaths", x, y) == n_cpaths
    assert var("Theta_hat_cpaths", x, y) == pytest.approx(kinship)
    assert float(PED.kinship(*PED.index([x, y]))) == pytest.approx(kinship)


def test_a_recent_base_generation_makes_the_older_ancestors_founders():
    """Clause 3 reads "recent" common ancestors: with t_B = 1 the generation-0 ancestors D and E are
    not recent, and c1, n1 no longer break Max-MRCAs."""
    c1, n1 = PED.index(["c1", "n1"])
    assert PED.max_mrcas(c1, n1, base_generation=1)["violated"] is False
    assert PED.max_mrcas(c1, n1)["violated"] is True
