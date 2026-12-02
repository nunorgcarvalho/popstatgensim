"""Age-at-measurement hooks for the export tests (see popstatgensim.export.ages)."""

from __future__ import annotations

import numpy as np


def visit_age(ctx, *, reference_year):
    """Each sample is measured 0-4 years after the reference year (a per-individual draw)."""
    return reference_year - ctx.birth_years + ctx.rng("test_visit").integers(0, 5, size=ctx.n)


def wrong_shape(ctx, *, reference_year):
    return np.zeros(ctx.n + 1)
