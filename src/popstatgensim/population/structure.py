"""Population structure after the founders: demes, migration between them, and their positions.

A :class:`Structure` says how many offspring each deme produces per generation (so the population
size is constant, deme by deme) and how adults move between their birth deme and the deme they
mate in. Each generation (design section 6.2):

1. every adult draws a **mating deme** from its birth deme's row of ``migration``
   (:meth:`Structure.migrate`, one categorical draw per adult from the stream
   ``("migration", g)``);
2. mating happens within mating demes (:mod:`popstatgensim.mating`);
3. a child's ``deme`` is the deme its parents mated in, and deme ``k`` produces exactly
   ``sizes[k]`` offspring.

Merging, splitting and admixing populations are changes of ``sizes`` and ``migration`` between
runs; a structure is a spec, so it can be replaced at any time.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..core.spec import Spec

__all__ = ["Structure"]


class Structure(Spec):
    """Demes with migration.

    Parameters
    ----------
    sizes : tuple of int
        Offspring per deme per generation, ``(D,)``. Each must be >= 0 and their sum > 0. A deme
        of size 0 produces no offspring (its adults still mate; their unions are childless).
    migration : (D, D) float64 array or None
        ``migration[k, l]`` is the probability that an adult born in deme ``k`` mates in deme
        ``l``; rows sum to 1. None means no migration (the identity).
    coords : (D, 2) float64 array or None
        Deme positions, for ``Field`` components and plots.
    names : tuple of str or None
        Deme names (unique). None means no names are given (`deme_names` then reports
        ``"deme0", "deme1", ...``). The presets name their demes as the founder generators do:
        ``"deme<k>"`` (`panmictic`, `islands`) and ``"x<ix>y<iy>"`` (`grid`), so founder deme ``k``
        and structure deme ``k`` carry the same name; a `Population` refuses a structure whose
        names differ from the founders' (or the previous structure's) unless given a ``deme_map``.

    Examples
    --------
    >>> Structure.panmictic(1000)                      # one deme, no structure
    >>> Structure.islands(4, n=250, m=0.01)             # island model
    >>> Structure.grid(8, 8, n=100, m=0.05)             # stepping stone on an 8 x 8 grid
    """

    sizes: tuple[int, ...]
    migration: NDArray[np.float64] | None = None
    coords: NDArray[np.float64] | None = None
    names: tuple[str, ...] | None = None

    def validate(self):
        D = len(self.sizes)
        if D == 0:
            raise ValueError("sizes must name at least one deme")
        if any(s < 0 for s in self.sizes) or sum(self.sizes) <= 0:
            raise ValueError(f"sizes must be >= 0 with a positive total, got {self.sizes}")
        if self.migration is not None:
            M = self.migration
            if M.shape != (D, D):
                raise ValueError(f"migration must have shape ({D}, {D}), got {M.shape}")
            if not np.all(np.isfinite(M)) or (M < 0).any():
                raise ValueError("migration probabilities must be finite and >= 0")
            if not np.allclose(M.sum(axis=1), 1.0, rtol=0, atol=1e-9):
                raise ValueError("every row of migration must sum to 1")
        if self.coords is not None:
            if self.coords.shape != (D, 2):
                raise ValueError(f"coords must have shape ({D}, 2), got {self.coords.shape}")
            if not np.all(np.isfinite(self.coords)):
                raise ValueError("coords must be finite")
        if self.names is not None:
            if len(self.names) != D:
                raise ValueError(f"names must have {D} entries, got {len(self.names)}")
            if len(set(self.names)) != D:
                raise ValueError("names must be unique")

    # --- constructors ------------------------------------------------------------------------

    @classmethod
    def panmictic(cls, n: int) -> "Structure":
        """One deme of ``n`` individuals, named ``"deme0"``: no structure."""
        return cls(sizes=(int(n),), names=("deme0",))

    @classmethod
    def islands(cls, k: int, n, m: float) -> "Structure":
        """Island model: ``k`` demes named ``"deme<i>"``, each adult mates outside its birth deme
        with probability ``m``.

        Migrants go to each of the other ``k - 1`` islands with probability ``m / (k - 1)``.

        Parameters
        ----------
        k : int
            Number of islands.
        n : int or sequence of int
            Offspring per island (one value for all, or one per island).
        m : float
            Migration probability per adult per generation, in [0, 1].
        """
        k = int(k)
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not 0.0 <= m <= 1.0:
            raise ValueError(f"m must be in [0, 1], got {m}")
        sizes = _sizes(n, k)
        names = tuple(f"deme{i}" for i in range(k))
        if k == 1:
            return cls(sizes=sizes, migration=np.ones((1, 1)), names=names)
        M = np.full((k, k), m / (k - 1))
        np.fill_diagonal(M, 1.0 - m)
        return cls(sizes=sizes, migration=M, names=names)

    @classmethod
    def grid(cls, nx: int, ny: int, n, m: float) -> "Structure":
        """Stepping-stone model on an ``nx`` by ``ny`` grid with nearest-neighbour migration rate ``m``.

        Demes are numbered row-major, ``deme = iy * nx + ix``, with ``coords[deme] = (ix, iy)``
        and names ``"x<ix>y<iy>"`` (as `founders.Structured.grid`).
        An adult moves to each of its four nearest neighbours with probability ``m / 4``; at the
        edges a missing neighbour's share stays home (reflecting boundary). The matrix is then
        symmetric and doubly stochastic, so with equal deme sizes every deme expects as many
        immigrants as emigrants and the number of adults mating in each deme stays balanced in
        expectation.

        Parameters
        ----------
        nx, ny : int
            Grid dimensions.
        n : int or sequence of int
            Offspring per deme (one value for all, or one per deme in deme order).
        m : float
            Total emigration probability of an interior deme, in [0, 1].
        """
        nx, ny = int(nx), int(ny)
        if nx < 1 or ny < 1:
            raise ValueError(f"grid dimensions must be >= 1, got {nx} x {ny}")
        if not 0.0 <= m <= 1.0:
            raise ValueError(f"m must be in [0, 1], got {m}")
        D = nx * ny
        ix, iy = np.arange(D) % nx, np.arange(D) // nx
        M = np.zeros((D, D))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jy = ix + dx, iy + dy
            ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
            M[np.flatnonzero(ok), (jy * nx + jx)[ok]] = m / 4.0
        M[np.arange(D), np.arange(D)] = 1.0 - M.sum(axis=1)
        coords = np.column_stack([ix, iy]).astype(np.float64)
        names = tuple(f"x{a}y{b}" for a, b in zip(ix.tolist(), iy.tolist()))
        return cls(sizes=_sizes(n, D), migration=M, coords=coords, names=names)

    # --- derived -----------------------------------------------------------------------------

    @property
    def n_demes(self) -> int:
        return len(self.sizes)

    @property
    def n(self) -> int:
        """Total offspring per generation."""
        return int(sum(self.sizes))

    @property
    def deme_names(self) -> tuple[str, ...]:
        return self.names if self.names is not None else tuple(f"deme{k}" for k in range(self.n_demes))

    def migration_matrix(self) -> np.ndarray:
        """(D, D) float64 migration matrix (the identity when ``migration`` is None)."""
        if self.migration is None:
            return np.eye(self.n_demes)
        return np.array(self.migration)

    def migrate(self, birth_deme, rng: np.random.Generator) -> np.ndarray:
        """Draw each adult's mating deme from its birth deme's migration row.

        Parameters
        ----------
        birth_deme : (n,) int
            Birth deme of each adult, in ``0..D-1``.
        rng : numpy.random.Generator
            Normally ``streams.get("migration", g)``. Exactly one uniform is drawn per adult, in
            order, so the result for one adult does not depend on the demes of the others.

        Returns
        -------
        (n,) int32
            Mating deme of each adult.
        """
        birth = np.asarray(birth_deme)
        if birth.ndim != 1 or (birth.size and birth.dtype.kind not in "iu"):
            raise ValueError("birth_deme must be a 1-d integer array")
        D = self.n_demes
        if birth.size and (birth.min() < 0 or birth.max() >= D):
            raise ValueError(f"birth_deme values must be in 0..{D - 1} for this structure")
        u = rng.random(birth.size)
        if self.migration is None:
            return birth.astype(np.int32)
        cum = np.cumsum(self.migration, axis=1)
        cum[:, -1] = np.inf  # rows sum to 1 up to rounding; never fall off the end
        out = np.empty(birth.size, np.int32)
        for k in np.unique(birth):
            sel = birth == k
            # side="right" skips zero-probability demes (equal consecutive cumulative sums)
            out[sel] = np.searchsorted(cum[k], u[sel], side="right")
        return out


def _sizes(n, D: int) -> tuple[int, ...]:
    if np.ndim(n) == 0:
        return (int(n),) * D
    s = tuple(int(x) for x in n)
    if len(s) != D:
        raise ValueError(f"expected {D} deme sizes, got {len(s)}")
    return s
