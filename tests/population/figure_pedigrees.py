"""The pedigrees drawn in the figures of the ``relative_covariance`` writeup (popstatgenwriteups,
v2), as ``psgs.pedigree/1`` specs. Abstract people: the ids are the figure's node letters.

Generations are counted from the oldest drawn row (the figures' ``t`` is generation 0). Where a
figure does not say who is the mother, the first parent named in the caption is the mother.
"""

from __future__ import annotations


def _ind(id_, generation, mother=None, father=None):
    row = {"id": id_, "generation": generation}
    if mother is not None:
        row["mother"] = mother
    if father is not None:
        row["father"] = father
    return row


def _spec(rows, matings=()):
    out = {"schema": "psgs.pedigree/1", "individuals": rows}
    if matings:
        out["matings"] = [list(m) for m in matings]
    return out


#: fig:step-sib (figures/v2/step_sib_people.tikz): four parents joined by three matings, one
#: child per mating.
STEP_SIB = _spec([
    _ind("A", 0), _ind("B", 0), _ind("C", 0), _ind("D", 0),
    _ind("E", 1, "A", "B"), _ind("F", 1, "C", "B"), _ind("G", 1, "C", "D"),
])

#: fig:path-example (figures/v2/path_example_pedigree.tikz): the highlighted path
#: Lin(i,D), Mu(D,F), Lin(Q,F), Mu(Q,L), Lin(L,j) and the dimmed individuals around it.
PATH_EXAMPLE = _spec([
    _ind("Q", 0), _ind("R", 0), _ind("K", 0), _ind("L", 0),
    _ind("i", 1), _ind("M", 1), _ind("N", 1), _ind("H", 1, "Q", "R"), _ind("j", 1, "K", "L"),
    _ind("C", 2, "i", "M"), _ind("O", 2), _ind("P", 2), _ind("G", 2, "H", "N"),
    _ind("D", 3, "C", "O"), _ind("E", 3), _ind("F", 3, "G", "P"),
], matings=[("R", "K"), ("D", "E"), ("E", "F")])

#: fig:ibd-cousins (figures/v2/ibd_cousins.tikz): full first cousins i and j whose fathers are
#: full brothers; their mothers are outside the drawn pedigree (founders here).
IBD_COUSINS = _spec([
    _ind("GM", 0), _ind("GF", 0),
    _ind("Fi", 1, "GM", "GF"), _ind("Fj", 1, "GM", "GF"), _ind("Mi", 1), _ind("Mj", 1),
    _ind("i", 2, "Mi", "Fi"), _ind("j", 2, "Mj", "Fj"),
])

#: fig:double-half-cousins (Appendix C): M and P are mates with no drawn children; i and j
#: descend from M through maternal half-siblings a1, a2 and from P through paternal
#: half-siblings b1, b2.
DOUBLE_HALF_COUSINS = _spec([
    _ind("X1", 0), _ind("M", 0), _ind("X2", 0), _ind("Y2", 0), _ind("P", 0), _ind("Y1", 0),
    _ind("a1", 1, "M", "X1"), _ind("a2", 1, "M", "X2"),
    _ind("b2", 1, "Y2", "P"), _ind("b1", 1, "Y1", "P"),
    _ind("i", 2, "a1", "b1"), _ind("j", 2, "a2", "b2"),
], matings=[("M", "P")])

#: fig:fractional-degree (Appendix C): half-siblings i and j (mother M) whose fathers F1 and
#: F2 are full brothers (children of G1 and G2).
FRACTIONAL_DEGREE = _spec([
    _ind("G1", 0), _ind("G2", 0),
    _ind("F1", 1, "G1", "G2"), _ind("M", 1), _ind("F2", 1, "G1", "G2"),
    _ind("i", 2, "M", "F1"), _ind("j", 2, "M", "F2"),
])

FIGURES = {
    "step_sib": STEP_SIB,
    "path_example": PATH_EXAMPLE,
    "ibd_cousins": IBD_COUSINS,
    "double_half_cousins": DOUBLE_HALF_COUSINS,
    "fractional_degree": FRACTIONAL_DEGREE,
}
