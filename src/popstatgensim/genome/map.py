"""Genetic maps and the integer tick axis (design section 4.2)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["GenomeMap"]

#: Ticks per Morgan are chosen so the whole linked genome spans at most 2**31 ticks ...
_AXIS_TICKS = 2**31
#: ... and at most this many ticks per Morgan (so short maps keep a sensible resolution).
_MAX_TICKS_PER_MORGAN = 2**26
_TINY = 1e-300

# Approximate sex-averaged genetic lengths (cM) of human autosomes 1-22, in the proportions of
# the HapMap II (GRCh37) recombination map. `human_like` rescales them so that all 22 sum to
# exactly 35.6 Morgans.
_HUMAN_CM = np.array([
    286.28, 268.84, 223.36, 214.54, 204.09, 192.03, 187.16, 168.00, 166.36, 181.14, 158.22,
    174.68, 125.71, 120.20, 141.35, 134.04, 128.49, 117.71, 107.73, 108.22, 62.79, 74.11,
])
_HUMAN_TOTAL_MORGANS = 35.6
# GRCh37 autosome lengths (bp).
_HUMAN_BP = np.array([
    249250621, 243199373, 198022430, 191154276, 180915260, 171115067, 159138663, 146364022,
    141213431, 135534747, 135006516, 133851895, 115169878, 107349540, 102531392, 90354753,
    81195210, 78077248, 59128983, 63025520, 48129895, 51304566,
], dtype=np.int64)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class GenomeMap:
    """Sites of a diploid genome on chromosomes, with their genetic positions.

    Sites are indexed ``0..M-1`` sorted by chromosome then position. All chromosomes are laid
    end to end on one integer *tick* axis (uint32): chromosome ``c`` occupies
    ``[chrom_ticks[c], chrom_ticks[c+1])`` and a site sits at its chromosome's start plus
    ``round(pos_cm / 100 * ticks_per_morgan)``, clipped inside the chromosome. A crossover *at*
    tick ``x`` switches the copied strand for every position ``>= x``.

    Parameters
    ----------
    chrom : (M,) int32
        Chromosome index ``0..C-1`` of each site, non-decreasing.
    pos_bp : (M,) int64
        Physical position, strictly increasing within a chromosome.
    pos_cm : (M,) float64
        Genetic position in cM from the chromosome's start, non-decreasing within a chromosome.
    chrom_cm : (C,) float64
        Genetic length of each chromosome (at least its last site's ``pos_cm``).
    unlinked : bool
        True when every site assorts independently (free recombination). The tick axis is then
        unused by the simulator; it is still defined from the positions given.

    Notes
    -----
    Arrays are copied on construction and stored read-only. ``ticks_per_morgan`` is
    ``min(floor(2**31 / max(L, tiny)), 2**26)`` where ``L`` is the sum of ``chrom_cm`` in Morgans
    (for a linked map ``L == morgans``). Every chromosome spans at least one tick, so a
    chromosome of length 0 still has a place on the axis.
    """

    chrom: np.ndarray
    pos_bp: np.ndarray
    pos_cm: np.ndarray
    chrom_cm: np.ndarray
    unlinked: bool = False
    _ticks: np.ndarray = field(init=False, repr=False, compare=False)
    _chrom_ticks: np.ndarray = field(init=False, repr=False, compare=False)
    _tpm: float = field(init=False, repr=False, compare=False)
    _site_offsets: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        chrom_cm = np.array(self.chrom_cm, dtype=np.float64, copy=True).reshape(-1)
        n_chrom = chrom_cm.shape[0]
        if n_chrom < 1:
            raise ValueError("chrom_cm must name at least one chromosome")
        if not np.all(np.isfinite(chrom_cm)) or np.any(chrom_cm < 0):
            raise ValueError("chrom_cm must be finite and non-negative")

        chrom_in = np.asarray(self.chrom)
        if chrom_in.ndim != 1 or chrom_in.shape[0] < 1:
            raise ValueError("chrom must be a non-empty 1-D array")
        if chrom_in.dtype.kind not in "iu":
            raise TypeError("chrom must hold integers")
        if chrom_in.min() < 0 or chrom_in.max() >= n_chrom:
            raise ValueError(f"chrom values must lie in [0, {n_chrom})")
        chrom = chrom_in.astype(np.int32, copy=True)
        m = chrom.shape[0]
        pos_bp_in = np.asarray(self.pos_bp)
        if pos_bp_in.dtype.kind not in "iu":
            raise TypeError("pos_bp must hold integers")
        pos_bp = pos_bp_in.astype(np.int64, copy=True).reshape(-1)
        pos_cm = np.array(self.pos_cm, dtype=np.float64, copy=True).reshape(-1)
        if pos_bp.shape[0] != m or pos_cm.shape[0] != m:
            raise ValueError("chrom, pos_bp and pos_cm must have the same length")
        if np.any(np.diff(chrom) < 0):
            raise ValueError("chrom must be non-decreasing (sites sorted by chromosome)")
        if not np.all(np.isfinite(pos_cm)) or np.any(pos_cm < 0):
            raise ValueError("pos_cm must be finite and non-negative")
        same = chrom[1:] == chrom[:-1]
        if np.any(np.diff(pos_bp)[same] <= 0):
            raise ValueError("pos_bp must be strictly increasing within a chromosome")
        if np.any(np.diff(pos_cm)[same] < 0):
            raise ValueError("pos_cm must be non-decreasing within a chromosome")
        if np.any(pos_cm > chrom_cm[chrom] * (1 + 1e-12) + 1e-12):
            raise ValueError("chrom_cm must be at least the last pos_cm of each chromosome")

        axis_morgans = float(chrom_cm.sum()) / 100.0
        tpm = float(min(np.floor(_AXIS_TICKS / max(axis_morgans, _TINY)), _MAX_TICKS_PER_MORGAN))
        widths = np.maximum(1, np.rint(chrom_cm / 100.0 * tpm)).astype(np.int64)
        chrom_ticks = np.zeros(n_chrom + 1, dtype=np.int64)
        np.cumsum(widths, out=chrom_ticks[1:])
        if chrom_ticks[-1] > np.iinfo(np.uint32).max:  # pragma: no cover - excluded by tpm
            raise OverflowError("genome does not fit on the uint32 tick axis")
        rel = np.rint(pos_cm / 100.0 * tpm).astype(np.int64)
        rel = np.minimum(rel, widths[chrom] - 1)
        ticks = (chrom_ticks[chrom] + rel).astype(np.uint32)
        site_offsets = np.searchsorted(chrom, np.arange(n_chrom + 1), side="left").astype(np.int64)

        set_ = object.__setattr__
        set_(self, "chrom", _readonly(chrom))
        set_(self, "pos_bp", _readonly(pos_bp))
        set_(self, "pos_cm", _readonly(pos_cm))
        set_(self, "chrom_cm", _readonly(chrom_cm))
        set_(self, "unlinked", bool(self.unlinked))
        set_(self, "_ticks", _readonly(ticks))
        set_(self, "_chrom_ticks", _readonly(chrom_ticks.astype(np.uint32)))
        set_(self, "_tpm", tpm)
        set_(self, "_site_offsets", _readonly(site_offsets))

    # -- derived quantities -----------------------------------------------------------------

    @property
    def n_sites(self) -> int:
        """Number of sites ``M``."""
        return int(self.chrom.shape[0])

    @property
    def n_chrom(self) -> int:
        """Number of chromosomes ``C``."""
        return int(self.chrom_cm.shape[0])

    @property
    def morgans(self) -> float:
        """Total map length in Morgans (0.0 for an unlinked map)."""
        return 0.0 if self.unlinked else float(self.chrom_cm.sum()) / 100.0

    @property
    def ticks(self) -> np.ndarray:
        """(M,) uint32 tick of every site (read-only)."""
        return self._ticks

    @property
    def chrom_ticks(self) -> np.ndarray:
        """(C+1,) uint32 chromosome boundaries on the tick axis (read-only)."""
        return self._chrom_ticks

    @property
    def ticks_per_morgan(self) -> float:
        """Ticks per Morgan of the axis."""
        return self._tpm

    @property
    def total_ticks(self) -> int:
        """Length of the tick axis, ``chrom_ticks[-1]``."""
        return int(self._chrom_ticks[-1])

    @property
    def chrom_sites(self) -> np.ndarray:
        """(C+1,) int64: sites of chromosome ``c`` are ``chrom_sites[c]:chrom_sites[c+1]``."""
        return self._site_offsets

    # -- constructors -----------------------------------------------------------------------

    @classmethod
    def uniform(cls, n_sites: int, n_chrom: int = 1, morgans: float = 1.0,
                bp_per_cm: float = 1e6) -> "GenomeMap":
        """Evenly spaced sites on ``n_chrom`` chromosomes of equal length.

        Chromosome ``c`` gets ``n_sites // n_chrom`` sites (the first ``n_sites % n_chrom``
        chromosomes one more) at genetic positions ``(k + 1/2) * L / n_c``, ``L = 100 * morgans
        / n_chrom`` cM, and physical positions ``round(pos_cm * bp_per_cm)``.
        """
        n_sites, n_chrom = int(n_sites), int(n_chrom)
        if n_sites < 1 or n_chrom < 1:
            raise ValueError("n_sites and n_chrom must be positive")
        if not np.isfinite(morgans) or morgans < 0:
            raise ValueError("morgans must be finite and non-negative")
        length_cm = 100.0 * float(morgans) / n_chrom
        per = np.full(n_chrom, n_sites // n_chrom, dtype=np.int64)
        per[: n_sites % n_chrom] += 1
        chrom = np.repeat(np.arange(n_chrom, dtype=np.int32), per)
        k = np.arange(n_sites) - np.repeat(np.cumsum(per) - per, per)
        pos_cm = (k + 0.5) * length_cm / np.repeat(np.maximum(per, 1), per)
        if length_cm > 0:
            pos_bp = np.rint(pos_cm * bp_per_cm).astype(np.int64)
        else:
            pos_bp = k.astype(np.int64) + 1
        return cls(chrom, pos_bp, pos_cm, np.full(n_chrom, length_cm))._with_recipe(
            kind="uniform", n_sites=n_sites, n_chrom=n_chrom, morgans=float(morgans),
            bp_per_cm=float(bp_per_cm))

    @classmethod
    def unlinked_sites(cls, n_sites: int) -> "GenomeMap":
        """``n_sites`` sites that all assort independently (one nominal chromosome)."""
        n_sites = int(n_sites)
        if n_sites < 1:
            raise ValueError("n_sites must be positive")
        return cls(np.zeros(n_sites, dtype=np.int32), np.arange(1, n_sites + 1, dtype=np.int64),
                   np.zeros(n_sites), np.zeros(1), unlinked=True)._with_recipe(
            kind="unlinked_sites", n_sites=n_sites)

    @classmethod
    def human_like(cls, n_sites: int, n_chrom: int = 22) -> "GenomeMap":
        """Human-like autosomes: approximate sex-averaged lengths, 35.6 Morgans over all 22.

        Uses the first ``n_chrom`` autosomes (``n_chrom <= 22``) at their own lengths, so the
        total is 35.6 Morgans only for ``n_chrom = 22``. Sites are allocated to chromosomes in
        proportion to physical length (GRCh37) and evenly spaced in bp; genetic position is
        linear in bp within a chromosome.
        """
        n_sites, n_chrom = int(n_sites), int(n_chrom)
        if not 1 <= n_chrom <= 22:
            raise ValueError("n_chrom must be between 1 and 22")
        if n_sites < 1:
            raise ValueError("n_sites must be positive")
        cm = _HUMAN_CM * (100.0 * _HUMAN_TOTAL_MORGANS / _HUMAN_CM.sum())
        cm, bp = cm[:n_chrom], _HUMAN_BP[:n_chrom]
        share = n_sites * bp / bp.sum()
        per = np.floor(share).astype(np.int64)
        rest = n_sites - int(per.sum())
        per[np.argsort(-(share - per), kind="stable")[:rest]] += 1
        chrom = np.repeat(np.arange(n_chrom, dtype=np.int32), per)
        k = np.arange(n_sites) - np.repeat(np.cumsum(per) - per, per)
        nc = np.repeat(np.maximum(per, 1), per)
        frac = (k + 0.5) / nc
        pos_bp = np.floor(frac * np.repeat(bp, per)).astype(np.int64) + 1
        pos_cm = frac * np.repeat(cm, per)
        return cls(chrom, pos_bp, pos_cm, cm)._with_recipe(kind="human_like", n_sites=n_sites,
                                                          n_chrom=n_chrom)

    @classmethod
    def from_arrays(cls, chrom, pos_bp, pos_cm, chrom_cm=None) -> "GenomeMap":
        """Build a map from arrays; ``chrom_cm`` defaults to each chromosome's last ``pos_cm``."""
        chrom = np.asarray(chrom)
        pos_cm = np.asarray(pos_cm, dtype=np.float64)
        if chrom_cm is None:
            if chrom.size == 0:
                raise ValueError("cannot infer chrom_cm from no sites")
            chrom_cm = np.zeros(int(chrom.max()) + 1)
            np.maximum.at(chrom_cm, chrom.astype(np.int64), pos_cm)
        return cls(chrom, pos_bp, pos_cm, chrom_cm)

    def subset(self, sites) -> "GenomeMap":
        """The map restricted to ``sites`` (a slice or sorted int array), on the same tick axis."""
        idx = np.arange(self.n_sites)[sites] if isinstance(sites, slice) else np.asarray(sites)
        if idx.dtype.kind not in "iu":
            raise TypeError("sites must be a slice or an integer array")
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("sites must select at least one site")
        if np.any(np.diff(idx) <= 0):
            raise ValueError("sites must be strictly increasing")
        if idx[0] < 0 or idx[-1] >= self.n_sites:
            raise IndexError("site index out of range")
        return GenomeMap(self.chrom[idx], self.pos_bp[idx], self.pos_cm[idx], self.chrom_cm,
                         unlinked=self.unlinked)

    # -- plain-JSON form ---------------------------------------------------------------------

    def _with_recipe(self, **recipe) -> "GenomeMap":
        object.__setattr__(self, "_recipe", recipe)
        return self

    def to_dict(self) -> dict:
        """Plain-JSON form, inverse of `from_dict`.

        A map made by `uniform`, `human_like` or `unlinked_sites` is written as that call
        (``{"kind": "uniform", "n_sites": ..., ...}``); any other map as its arrays
        (``{"kind": "arrays", "chrom": [...], "pos_bp": [...], "pos_cm": [...],
        "chrom_cm": [...], "unlinked": ...}``).
        """
        recipe = getattr(self, "_recipe", None)
        if recipe is not None:
            return dict(recipe)
        return {"kind": "arrays", "chrom": self.chrom.tolist(), "pos_bp": self.pos_bp.tolist(),
                "pos_cm": self.pos_cm.tolist(), "chrom_cm": self.chrom_cm.tolist(),
                "unlinked": bool(self.unlinked)}

    @classmethod
    def from_dict(cls, data: dict) -> "GenomeMap":
        """Rebuild a map from `to_dict`'s output."""
        d = dict(data)
        kind = d.pop("kind", "arrays")
        if kind == "uniform":
            return cls.uniform(**d)
        if kind == "human_like":
            return cls.human_like(**d)
        if kind == "unlinked_sites":
            return cls.unlinked_sites(**d)
        if kind == "arrays":
            return cls(np.asarray(d["chrom"], dtype=np.int64), np.asarray(d["pos_bp"], dtype=np.int64),
                       np.asarray(d["pos_cm"], dtype=np.float64),
                       np.asarray(d["chrom_cm"], dtype=np.float64),
                       unlinked=bool(d.get("unlinked", False)))
        raise ValueError(f"unknown GenomeMap kind {kind!r}; expected 'uniform', 'human_like', "
                         "'unlinked_sites' or 'arrays'")

    # -- value semantics --------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GenomeMap):
            return NotImplemented
        return (self.unlinked == other.unlinked
                and np.array_equal(self.chrom, other.chrom)
                and np.array_equal(self.pos_bp, other.pos_bp)
                and np.array_equal(self.pos_cm, other.pos_cm)
                and np.array_equal(self.chrom_cm, other.chrom_cm))

    def __repr__(self) -> str:
        kind = "unlinked" if self.unlinked else f"{self.morgans:.4g} Morgans"
        return f"GenomeMap(n_sites={self.n_sites}, n_chrom={self.n_chrom}, {kind})"
