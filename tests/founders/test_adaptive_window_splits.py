"""The adaptive DTWF window with deme splits inside the window (audit batch 5, #17): lineages of a
deme that starts inside the window move to its ancestor there, instead of meeting a zero size."""

from __future__ import annotations

import math

import pytest

msprime = pytest.importorskip("msprime")
demes = pytest.importorskip("demes")

from popstatgensim.founders.histories import adaptive_dtwf_window  # noqa: E402


def _split(t_split: float, n_anc: float = 1000.0, n_child: float = 500.0):
    b = demes.Builder(time_units="generations")
    b.add_deme("anc", epochs=[dict(start_size=n_anc, end_time=t_split)])
    b.add_deme("a", ancestors=["anc"], epochs=[dict(start_size=n_child)])
    b.add_deme("b", ancestors=["anc"], epochs=[dict(start_size=n_child)])
    return msprime.Demography.from_demes(b.resolve())


def _expected_window(t_split, k0, n_anc, n_child, threshold):
    """Direct recursion for the two-deme split: k per child until the split, then pooled."""
    ka = kb = 2.0 * k0
    k_anc = None
    for t in range(201):
        if t >= t_split and k_anc is None:
            k_anc = ka + kb
        if k_anc is None:
            ratio = max(ka, kb) / (2 * n_child)
        else:
            ratio = k_anc / (2 * n_anc)
        if t >= 10 and ratio < threshold:
            return float(t)
        if k_anc is None:
            two_n = 2 * n_child
            ka = two_n * -math.expm1(ka * math.log1p(-1 / two_n))
            kb = two_n * -math.expm1(kb * math.log1p(-1 / two_n))
        else:
            two_n = 2 * n_anc
            k_anc = two_n * -math.expm1(k_anc * math.log1p(-1 / two_n))
    return 200.0


def test_split_inside_the_window_moves_lineages_to_the_ancestor():
    dem = _split(15.0)
    w = adaptive_dtwf_window(dem, {"a": 200, "b": 200}, threshold=0.05)
    assert w == _expected_window(15, 200, 1000.0, 500.0, 0.05)
    assert 15.0 <= w < 200.0
    # one sampled deme: only its lineages move
    w1 = adaptive_dtwf_window(dem, {"a": 200}, threshold=0.05)
    assert 10.0 <= w1 <= w


def test_split_before_the_minimum_window_and_no_split_agree_on_a_single_deme():
    one = msprime.Demography.isolated_model([1000.0])
    w0 = adaptive_dtwf_window(one, {"pop_0": 400}, threshold=0.05)
    dem = _split(0.5, n_anc=1000.0, n_child=1000.0)
    # all lineages pooled into 'anc' (size 1000) from generation 1 on
    w = adaptive_dtwf_window(dem, {"a": 200, "b": 200}, threshold=0.05)
    assert w == pytest.approx(w0, abs=1.0)
