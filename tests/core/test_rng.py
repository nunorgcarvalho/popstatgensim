"""Tests of core/rng.py: named streams are reproducible and independent."""

import zlib

import numpy as np
import pytest

from popstatgensim.core import Streams


def test_same_arguments_same_values():
    s = Streams(7)
    a = s.get("meiosis", 3).random(100)
    b = s.get("meiosis", 3).random(100)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, Streams(7).get("meiosis", 3).random(100))


def test_matches_the_documented_construction():
    expected = np.random.default_rng(
        np.random.SeedSequence(7, spawn_key=(zlib.crc32(b"mating"), 2, 5))).integers(0, 2**62, 10)
    np.testing.assert_array_equal(Streams(7).get("mating", 2, 5).integers(0, 2**62, 10), expected)


def test_a_stream_is_unaffected_by_draws_from_others():
    s = Streams(11)
    ref = s.get("trait", 1).standard_normal(50)
    for name in ("meiosis", "mating", "founders"):
        s.get(name, 1).standard_normal(10_000)  # lots of unrelated draws
    np.testing.assert_array_equal(s.get("trait", 1).standard_normal(50), ref)


def test_different_names_keys_and_seeds_differ():
    s = Streams(1)
    draws = {
        "base": s.get("x", 0),
        "other name": s.get("y", 0),
        "other key": s.get("x", 1),
        "longer key": s.get("x", 0, 0),
        "no key": s.get("x"),
        "other seed": Streams(2).get("x", 0),
    }
    values = {k: g.integers(0, 2**63, 4).tolist() for k, g in draws.items()}
    assert len({tuple(v) for v in values.values()}) == len(values)


def test_streams_are_statistically_independent():
    # Correlation of 10^5 standard normals from two streams: sd ~ 0.0032, so |r| < 0.025 is a
    # ~8-sigma bound (fails far less than once in 10^6 runs).
    s = Streams(123)
    n = 100_000
    pairs = [(s.get("a", 0), s.get("b", 0)), (s.get("a", 0), s.get("a", 1)), (s.get("a"), s.get("a", 0))]
    for g1, g2 in pairs:
        r = np.corrcoef(g1.standard_normal(n), g2.standard_normal(n))[0, 1]
        assert abs(r) < 0.025


def test_seed_none_is_resolved_and_reproducible():
    s = Streams(None)
    assert isinstance(s.seed, int) and 0 <= s.seed < 2**63
    np.testing.assert_array_equal(s.get("x").random(5), Streams(s.seed).get("x").random(5))
    assert Streams(np.int64(5)).seed == 5
    assert repr(Streams(5)) == "Streams(seed=5)"


@pytest.mark.parametrize("seed, err", [(-1, ValueError), (1.5, TypeError), (True, TypeError), ("1", TypeError)])
def test_bad_seed(seed, err):
    with pytest.raises(err, match="seed must be a non-negative integer"):
        Streams(seed)


def test_bad_name_and_key():
    s = Streams(0)
    with pytest.raises(TypeError, match="non-empty str"):
        s.get("")
    with pytest.raises(ValueError, match="key of stream 'x'"):
        s.get("x", -1)
    with pytest.raises(TypeError, match="key of stream 'x'"):
        s.get("x", 0.5)
