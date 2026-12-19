"""`spans_generations` on a `PathSignature` agrees with the named relations (audit batch 5, #33:
avuncular and first cousins once removed, given as signatures, read as same-generation)."""

from __future__ import annotations

from popstatgensim.population import relations as R


def test_signatures_span_generations_as_their_named_relations_do():
    checked = 0
    for name in R.relation_names():
        sig = R.get_relation(name).signature
        if sig is None:
            continue
        assert R.spans_generations(sig) == R.spans_generations(name), name
        checked += 1
    assert checked >= 10
    for name in ("avuncular", "first_cousins_once_removed"):
        assert R.spans_generations(R.get_relation(name).signature)
