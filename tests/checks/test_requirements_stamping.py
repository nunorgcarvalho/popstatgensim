"""`Engine.requirements` completes each study once and stamps its replicates into the completion
(`study.complete.with_replicate`). The studies must be the ones completing every replicate's sheet
gives: the same digests, specs and roles, in the same order."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import expr as ex
from popstatgensim.core.errors import SpecError
from popstatgensim.study import complete, digest
from popstatgensim.study.complete import seed_digest, with_replicate

sys.path.insert(0, str(Path(__file__).parent))
from test_engine import sweep_plan  # noqa: E402
from test_redraw_requirements import SYMBOLS, claim, sheet  # noqa: E402

SLICE = Path(__file__).parent / "fixtures" / "slice_plan.json"


def draws_plan():
    """A scenario with a traits-level claim (draws below the population) and a plain one."""
    ensemble = claim("en", ex.Stat("mean", (ex.Sym("V_A", ()),), (), ()), ex.Sym("VA0", ()),
                     options={"replicate_level": "traits"})
    plain = claim("plain", ex.Sym("x0", ()), ex.Num(1), options={})
    return {"schema": "psgs.plan/1", "document": {}, "conventions": {}, "tolerance": {},
            "relation_sets": {}, "symbols": copy.deepcopy(SYMBOLS), "items": [ensemble, plain],
            "scenarios": {"sc": {"kind": "simulation", "profiles": {"toy": sheet()},
                                 "replicates": {"population": 3, "traits": 4}}}}


def both(eng: E.Engine):
    new, old = eng.requirements(), eng._requirements(per_replicate=True)
    return new, old


@pytest.mark.parametrize("make", [
    lambda: E.Engine(draws_plan(), "toy"),
    lambda: E.Engine(sweep_plan("1/(2*count(y))")),
    lambda: E.Engine(json.loads(SLICE.read_text()), "toy"),
], ids=["draws", "sweep", "slice"])
def test_stamped_studies_are_the_per_replicate_studies(make):
    new, old = both(make())
    assert len(new) > 1
    assert [s.digest for s in new] == [s.digest for s in old]
    assert [s.spec for s in new] == [s.spec for s in old]
    assert [s.roles for s in new] == [s.roles for s in old]
    assert all(digest(s.spec) == s.digest for s in new)
    # a stamped spec is still a completion: completing it again changes nothing
    assert all(complete(s.spec) == s.spec for s in new)
    # and several replicates were stamped from one completion
    assert max(r.replicate for s in new for r in s.roles) >= 2


def test_with_replicate_equals_completing_at_that_replicate():
    base = sheet()
    base["measurements"] = [{"id": "m", "quantity": "mean(x)", "on": {"generation": 0}}]
    at0 = complete({**base, "population": {**base["population"], "seed": {"project": 1, "replicate": 0}}})
    pd = seed_digest(at0["population"])
    for r in (0, 1, 7):
        want = complete({**base, "population": {**base["population"],
                                                "seed": {"project": 1, "replicate": r}}})
        assert with_replicate(at0, r) == want
        assert with_replicate(at0, r, population_digest=pd) == want
    assert with_replicate(at0, 1)["population"]["seed"]["value"] != at0["population"]["seed"]["value"]
    # the input is not changed
    assert at0["population"]["seed"]["replicate"] == 0


def test_with_replicate_refuses_a_plain_integer_seed():
    s = complete({**sheet(), "population": {**sheet()["population"], "seed": 5}})
    with pytest.raises(SpecError):
        with_replicate(s, 1)
