"""Named, independent random streams derived from one seed.

There is no global random state in popstatgensim. Every random draw takes a
``numpy.random.Generator`` obtained from :meth:`Streams.get`, named after its purpose and keyed by
whatever indexes it (usually the generation)::

    streams = Streams(seed=1)
    rng = streams.get("meiosis", g)     # draw everything this step needs from `rng`

Because each stream is a pure function of ``(seed, name, key)``, adding, removing or reordering
draws in one part of a simulation (say, the trait model) does not change the values of any other
stream (say, the genomes).
"""

from __future__ import annotations

import operator
import zlib

import numpy as np


def _nonneg_int(value, what: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what} must be a non-negative integer, got bool {value!r}")
    try:
        out = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{what} must be a non-negative integer, got {type(value).__name__} {value!r}"
        ) from None
    if out < 0:
        raise ValueError(f"{what} must be a non-negative integer, got {out}")
    return out


class Streams:
    """Factory of independent, reproducible random generators.

    Parameters
    ----------
    seed : int or None
        Non-negative integer seed. If None, a fresh 63-bit seed is drawn from OS entropy; read it
        back from :attr:`seed` to reproduce the run.
    """

    def __init__(self, seed: int | None = None):
        if seed is None:
            seed = int(np.random.SeedSequence().entropy) % (2**63)
        self._seed = _nonneg_int(seed, "seed")

    @property
    def seed(self) -> int:
        """The resolved integer seed."""
        return self._seed

    def get(self, name: str, *key: int) -> np.random.Generator:
        """Return a fresh generator for stream ``name`` and integer ``key``.

        The generator is built from ``SeedSequence(seed, spawn_key=(crc32(name), *key))``.
        Calling ``get`` twice with the same arguments returns generators that produce the same
        values, so draw everything a step needs from one call.

        Parameters
        ----------
        name : str
            Purpose of the stream, e.g. ``"meiosis"``, ``"mating"``, ``"trait:height"``.
        *key : int
            Non-negative integers indexing the stream, e.g. the generation.

        Returns
        -------
        numpy.random.Generator
        """
        if not isinstance(name, str) or not name:
            raise TypeError(f"stream name must be a non-empty str, got {name!r}")
        keys = tuple(_nonneg_int(k, f"key of stream {name!r}") for k in key)
        ss = np.random.SeedSequence(self._seed, spawn_key=(zlib.crc32(name.encode("utf-8")), *keys))
        return np.random.Generator(np.random.PCG64(ss))

    def __repr__(self) -> str:
        return f"Streams(seed={self._seed})"
