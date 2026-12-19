"""`shift_graph` on a graph in years (audit batch 5, #22): the run-in is in generations, so the
graph is converted first (it subtracted generations from years)."""

from __future__ import annotations

import pytest

demes = pytest.importorskip("demes")

from popstatgensim.founders.histories import shift_graph  # noqa: E402


def _graph(units, gen_time, t):
    b = demes.Builder(time_units=units, generation_time=gen_time)
    b.add_deme("anc", epochs=[dict(start_size=1000, end_time=t)])
    b.add_deme("pop", ancestors=["anc"], epochs=[dict(start_size=500)])
    return b.resolve()


def test_years_are_shifted_in_generations():
    yrs = shift_graph(_graph("years", 25, 2500.0), 20)
    gens = shift_graph(_graph("generations", 1, 100.0), 20)
    assert yrs.time_units == "generations"
    assert yrs["pop"].start_time == pytest.approx(80.0)
    assert yrs["pop"].start_time == pytest.approx(gens["pop"].start_time)
