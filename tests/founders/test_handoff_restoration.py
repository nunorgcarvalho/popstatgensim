"""A hand-off size with ``preserve_growth_at_handoff`` (audit batch 5, #6): the hand-off
generation takes the target size and the curve resumes from generation 1, also when the history
has an epoch boundary at or before generation 1 (run-in 59 under ``uk_handoff60@1``)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("msprime")
pytest.importorskip("demes")

from popstatgensim.founders import Coalescent  # noqa: E402


@pytest.mark.parametrize("runin", [60.0, 59.0, 58.5])
def test_curve_resumes_after_the_handoff_generation(runin):
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 10.0, 145.5, 400.0])
    curve = Coalescent(samples={"UK": 100}, model="uk_handoff60@1", runin=runin)
    moved = Coalescent(samples={"UK": 100}, model="uk_handoff60@1", runin=runin,
                       handoff_size=50_000)
    a = curve.demography_model().debug().population_size_trajectory(t)[:, 0]
    b = moved.demography_model().debug().population_size_trajectory(t)[:, 0]
    np.testing.assert_allclose(b[:2], 50_000.0)
    np.testing.assert_allclose(b[2:], a[2:], rtol=1e-9)
