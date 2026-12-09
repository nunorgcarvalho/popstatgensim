"""De novo mutation: the symmetric flip of transmitted alleles (psgw Gamete formation box).

Each transmitted allele flips with probability ``nu`` (the mutation rate), independently of every
other site and gamete: ``G' = (1 - D) G + D (1 - G)`` with ``D ~ Bernoulli(nu)``. ``nu`` is a
scalar or one rate per site.

A generation's mutations are a `Mutations` record (CSR, like a `Transmission`): the sites at which
each gamete's allele differs from the parental allele it copied. Drawing it costs time and memory
in proportion to the number of mutations, not to gametes x sites: `draw_mutations` places them
with geometric gaps over the flattened (gamete, site) grid, which is exactly an independent
Bernoulli draw per cell. With rate 0 nothing is drawn at all (the simulator skips mutation
entirely and its results are those of a simulator without it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transmission import _as_rows, _csr_take, _ro_view

__all__ = ["Mutations", "draw_mutations", "mutation_rate", "rate_is_zero"]

#: Mutation positions drawn per chunk in `draw_mutations` (bounds the temporary memory). Part of
#: the random-number order: changing it changes the draws for a given seed.
DRAW_CHUNK = 2**20


@dataclass(frozen=True)
class Mutations:
    """De novo mutations of ``n_gametes`` gametes (CSR layout).

    Attributes
    ----------
    offsets : (n_gametes+1,) int64
        Gamete ``q``'s mutated sites are ``sites[offsets[q]:offsets[q+1]]``.
    sites : (offsets[-1],) uint32
        Site indices, strictly increasing within a gamete. The gamete carries the other allele
        than the parental allele it copied at each of them.

    Gametes are ordered as in a generation's `Transmission` (``2 j`` maternal, ``2 j + 1``
    paternal gamete of offspring ``j``). Arrays are stored as read-only views.
    """

    offsets: np.ndarray
    sites: np.ndarray

    def __post_init__(self) -> None:
        offsets = np.asarray(self.offsets)
        sites = np.asarray(self.sites)
        if offsets.ndim != 1 or sites.ndim != 1:
            raise ValueError("offsets and sites must be 1-D")
        if offsets.shape[0] < 1 or offsets[0] != 0 or offsets[-1] != sites.shape[0]:
            raise ValueError("offsets must run from 0 to the number of mutations")
        if offsets.shape[0] > 1 and np.diff(offsets).min() < 0:
            raise ValueError("offsets must be non-decreasing")
        set_ = object.__setattr__
        set_(self, "offsets", _ro_view(offsets.astype(np.int64, copy=False)))
        set_(self, "sites", _ro_view(sites.astype(np.uint32, copy=False)))

    @property
    def n_gametes(self) -> int:
        """Number of gametes."""
        return int(self.offsets.shape[0] - 1)

    @property
    def n_mutations(self) -> int:
        """Total number of mutations."""
        return int(self.sites.shape[0])

    @property
    def counts(self) -> np.ndarray:
        """(n_gametes,) int64 mutations per gamete."""
        return np.diff(self.offsets)

    @classmethod
    def empty(cls, n_gametes: int) -> "Mutations":
        """No mutation in any of ``n_gametes`` gametes."""
        return cls(np.zeros(int(n_gametes) + 1, dtype=np.int64), np.zeros(0, dtype=np.uint32))

    def take(self, gametes) -> "Mutations":
        """The given gametes, in that order."""
        rows = _as_rows(gametes, self.n_gametes)
        off, sites = _csr_take(self.offsets, self.sites, rows)
        return Mutations(off, sites)

    def gamete_of(self) -> np.ndarray:
        """(n_mutations,) int64 gamete of each mutation."""
        return np.repeat(np.arange(self.n_gametes, dtype=np.int64), self.counts)

    def validate(self, n_sites: int | None = None) -> None:
        """Raise ``ValueError`` unless sites are strictly increasing within each gamete (and below
        ``n_sites`` if given)."""
        if self.n_mutations == 0:
            return
        first = np.zeros(self.n_mutations, dtype=bool)
        starts = self.offsets[:-1][self.counts > 0]
        first[starts] = True
        idx = np.flatnonzero(~first)
        if np.any(self.sites[idx].astype(np.int64) <= self.sites[idx - 1]):
            raise ValueError("mutated sites are not strictly increasing within a gamete")
        if n_sites is not None and int(self.sites.max()) >= n_sites:
            raise ValueError("a mutated site is beyond the last site")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mutations):
            return NotImplemented
        return (np.array_equal(self.offsets, other.offsets)
                and np.array_equal(self.sites, other.sites))


def mutation_rate(rate, n_sites: int | None = None):
    """Check and normalize a mutation rate: a float in [0, 1], or (when ``n_sites`` is given or
    the rate is a sequence) a float64 array of per-site rates in [0, 1]. A per-site array whose
    rates are all equal becomes that scalar. Returns a float or a read-only (M,) array."""
    if rate is None:
        return 0.0
    if isinstance(rate, (bool, np.bool_)):
        raise TypeError("mutation_rate must be a number or one rate per site, got a bool")
    a = np.asarray(rate, dtype=np.float64)
    if a.ndim == 0:
        v = float(a)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"mutation_rate must be in [0, 1], got {v}")
        return v
    if a.ndim != 1:
        raise ValueError("mutation_rate must be a scalar or a 1-D array of per-site rates")
    if n_sites is not None and a.shape[0] != n_sites:
        raise ValueError(f"mutation_rate has {a.shape[0]} per-site rates but there are "
                         f"{n_sites} sites")
    if a.size and (not np.all(np.isfinite(a)) or a.min() < 0.0 or a.max() > 1.0):
        raise ValueError("per-site mutation rates must be in [0, 1]")
    if a.size == 0 or np.all(a == a[0]):
        return float(a[0]) if a.size else 0.0
    a = a.copy()
    a.setflags(write=False)
    return a


def rate_is_zero(rate) -> bool:
    """Whether a normalized rate (`mutation_rate`) is zero everywhere."""
    if isinstance(rate, np.ndarray):
        return not bool(np.any(rate > 0))
    return float(rate) == 0.0


def draw_mutations(n_sites: int, n_gametes: int, rate, rng: np.random.Generator) -> Mutations:
    """Draw the de novo mutations of ``n_gametes`` gametes on ``n_sites`` sites.

    Every (gamete, site) cell mutates independently with probability ``rate`` (scalar) or
    ``rate[site]`` (per-site rates). The cells are visited in gamete-major order and the gaps
    between mutated cells drawn as geometric variables (with the largest rate, then each candidate
    kept with probability ``rate[site] / max(rate)`` for per-site rates), so the cost is
    proportional to the number of mutations, not to ``n_gametes * n_sites``.

    Parameters
    ----------
    n_sites, n_gametes : int
    rate : float or (n_sites,) float array, in [0, 1]
    rng : numpy.random.Generator

    Returns
    -------
    Mutations
    """
    m, g = int(n_sites), int(n_gametes)
    rate = mutation_rate(rate, m if np.ndim(rate) else None)
    per_site = isinstance(rate, np.ndarray)
    top = float(rate.max()) if per_site else float(rate)
    total = m * g
    if top == 0.0 or total == 0:
        return Mutations.empty(g)
    chunk = max(64, min(DRAW_CHUNK, int(total * top * 1.05) + 64))
    pieces = []
    last = -1
    while True:
        gaps = rng.geometric(top, size=chunk)
        pos = last + np.cumsum(gaps, dtype=np.int64)
        done = pos[-1] >= total
        if done:
            pos = pos[:np.searchsorted(pos, total)]
        if pos.size:
            pieces.append(pos)
            last = int(pos[-1])
        if done:
            break
    flat = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64)
    gam = flat // m
    site = flat - gam * m
    if per_site and flat.size:
        keep = rng.random(flat.size) * top < rate[site]
        gam, site = gam[keep], site[keep]
    off = np.zeros(g + 1, dtype=np.int64)
    np.cumsum(np.bincount(gam, minlength=g), out=off[1:])
    return Mutations(off, site.astype(np.uint32))
