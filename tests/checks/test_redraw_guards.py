"""The guards of a traits-level ensemble (design 2.2, 2.3): the compile step names a trait the claim
reads that the redraw leaves fixed, and the judge reports an ensemble with no spread as an error."""

from __future__ import annotations

import copy

import pytest

from popstatgensim.checks.core.compile import CompileError, compile_plan
from popstatgensim.checks.core.texdoc import TexDoc

pytest.importorskip("yaml")
from test_ensemble_claims import EVAL, claim, display, tex_with, translation  # noqa: E402


def two_trait_translation(read: str):
    """Scenario ``rm`` with trait y driving mating and trait z riding on the same genomes; a claim
    at level ``traits`` on the variance of ``read`` (``y`` or ``z``)."""
    syms = [{"tex": "V_{Y}", "id": "V_Y", "psgs": "var(y.g)"}, {"tex": "V_{Z}", "id": "V_Z", "psgs": "var(z.g)"}]
    t = translation(claim("ens", "eq:ens", rf"\E[V_{{{read.upper()}}}]", f"V_{{{read.upper()}}}",
                          replicate_level="traits"), symbols=syms)
    t.scenarios["rm"]["replicates"] = {"population": 3, "traits": 5}
    for profile in t.scenarios["rm"]["profiles"].values():
        pop = profile["population"]
        pop["traits"] = {"traits": [
            {"name": "y", "components": [{"kind": "additive", "var": 0.5, "n_causal": 20},
                                         {"kind": "noise", "var": 0.5}]},
            {"name": "z", "components": [{"kind": "additive", "var": 0.5, "n_causal": 20},
                                         {"kind": "noise", "var": 0.5}]}]}
        pop["schedule"] = [{"generations": 1}, {"generations": 3,
                                                "mating": {"assortment": {"on": "y", "r": 0.4}}}]
    return t


def tex(read: str):
    r = read.upper()
    return tex_with(display("eq:ens", rf"\E[V_{{{r}}}] \;=\; V_{{{r}}}"))


def test_a_traits_claim_reading_a_trait_that_stays_names_it():
    with pytest.raises(CompileError) as e:
        compile_plan(two_trait_translation("y"), tex("y"), **EVAL)
    msg = str(e.value)
    assert "claim ens" in msg and "replicate_level traits reads y in scenario rm" in msg
    assert "the redraw does not cover" in msg and "replicate_level: population" in msg


def test_a_traits_claim_reading_the_redrawn_trait_of_a_scenario_with_a_driving_trait_compiles():
    d = compile_plan(two_trait_translation("z"), tex("z"), **EVAL)
    assert d["scenarios"]["rm"]["replicates"] == {"population": 3, "traits": 5}
