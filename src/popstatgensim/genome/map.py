"""Genetic maps and the integer tick axis (design section 4.2)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

__all__ = ["GenomeMap", "SEXES", "recombination_fraction"]

#: Ticks per Morgan are chosen so the whole linked genome spans at most 2**31 ticks ...
_AXIS_TICKS = 2**31
#: ... and at most this many ticks per Morgan (so short maps keep a sensible resolution).
_MAX_TICKS_PER_MORGAN = 2**26
_TINY = 1e-300
#: Parent sexes, as the rows of a sex-specific map and the codes of `draw_transmission`'s
#: ``parent_sex``: 0 female (a mother's meioses), 1 male (a father's).
SEXES = ("female", "male")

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


def _female_share(ratio) -> np.ndarray:
    """``2 r / (1 + r)``: the female map's share of twice the sex-averaged rate at local
    female-to-male rate ratio ``r`` (0 at ``r = 0``, 2 at ``r = inf``)."""
    r = np.asarray(ratio, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isposinf(r), 2.0, 2.0 * r / (1.0 + r))


def _increments(pos: np.ndarray, length: np.ndarray, offsets: np.ndarray):
    """``(d, tail)``: the map length of every site's interval (from the previous site of its
    chromosome, or the chromosome's start) and of every chromosome's tail (last site to end)."""
    d = np.empty_like(pos)
    tail = np.array(length, dtype=np.float64, copy=True)
    for c in range(offsets.shape[0] - 1):
        a, b = offsets[c], offsets[c + 1]
        if b > a:
            d[a:b] = np.diff(pos[a:b], prepend=0.0)
            tail[c] = length[c] - pos[b - 1]
    return d, tail


def _local_ratio(df: np.ndarray, dm: np.ndarray) -> np.ndarray:
    """Female-to-male ratio of interval lengths: ``df / dm``, ``inf`` where only the male
    length is 0, NaN where both are (no recombination in either map: no ratio)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.divide(df, dm)
    r[(dm == 0) & (df > 0)] = np.inf
    r[(dm == 0) & (df == 0)] = np.nan
    return r


def _check_nu(nu, unlinked: bool) -> float | None:
    """``interference_nu`` checked: None, or a finite positive float on a linked map."""
    if nu is None:
        return None
    if isinstance(nu, (bool, np.bool_)):
        raise TypeError("interference_nu must be a number or None")
    nu = float(nu)
    if not np.isfinite(nu) or nu <= 0:
        raise ValueError(f"interference_nu must be finite and positive, got {nu}")
    if unlinked:
        raise ValueError("an unlinked map cannot have crossover interference (no crossovers)")
    return nu


def recombination_fraction(d_morgans, nu: float | None = None) -> np.ndarray:
    """Recombination fraction between two points ``d`` Morgans apart on one chromosome: the map
    function of `GenomeMap`'s meiosis.

    ``nu = None`` (or 1): Haldane's ``(1 - exp(-2 d)) / 2``. Otherwise the gamma-renewal
    chiasma model of shape ``nu`` (`GenomeMap.interference_nu`). With chiasmata a stationary
    renewal process of gamma(``nu``, rate ``2 nu``) spacings (2 per Morgan) and no chromatid
    interference, Mather's formula ``r = (1 - p0(d)) / 2``, with ``p0`` the chance of no
    chiasma in the interval, gives

        r(d) = 1/2 [1 - Q(nu + 1, 2 nu d) + 2 d Q(nu, 2 nu d)],

    ``Q`` the regularized upper incomplete gamma function. For integer ``nu = m + 1`` this is
    the chi-square map function (Zhao, Speed and McPeek 1995); at ``nu = 1`` it is Haldane's.
    """
    d = np.maximum(np.asarray(d_morgans, dtype=np.float64), 0.0)
    if nu is None or float(nu) == 1.0:
        return 0.5 * -np.expm1(-2.0 * d)
    from scipy.special import gammaincc

    nu = float(nu)
    x = 2.0 * nu * d
    return 0.5 * (1.0 - gammaincc(nu + 1.0, x) + 2.0 * d * gammaincc(nu, x))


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
    pos_cm_female, pos_cm_male : (M,) float64, optional
        Sex-specific genetic positions (cM from the chromosome's start), non-decreasing within a
        chromosome: meioses of mothers draw their crossovers on the female map, meioses of
        fathers on the male map. Give both or neither; ``pos_cm`` must be their mean (to
        within 1e-9 relative). Without them (the default) every meiosis uses ``pos_cm``, as
        before.
    chrom_cm_female, chrom_cm_male : (C,) float64, optional
        Sex-specific chromosome lengths (their mean must be ``chrom_cm``). Default: each
        chromosome's sex-averaged tail beyond its last site split between the sexes at the
        local ratio of its last interval of positive length (1 if it has none).
    sex_ratio_fm : float, optional
        The constant-ratio preset: female positions ``pos_cm * 2 r / (1 + r)`` and male
        positions ``pos_cm * 2 / (1 + r)`` for ``r = sex_ratio_fm``, so the female map is ``r``
        times the male one everywhere and their mean is ``pos_cm``. Excludes the arrays. For a
        ratio that varies along the genome see `with_sex_ratios`.

    Notes
    -----
    Arrays are copied on construction and stored read-only. ``ticks_per_morgan`` is
    ``min(floor(2**31 / max(L, tiny)), 2**26)`` where ``L`` is the sum of ``chrom_cm`` in Morgans
    (for a linked map ``L == morgans``). Every chromosome spans at least one tick, so a
    chromosome of length 0 still has a place on the axis.

    **Sex-specific maps.** ``pos_cm`` and ``chrom_cm`` stay the sex-averaged map: they define the
    tick axis, so mosaics, IBD segments and every position-to-cM conversion are in sex-averaged
    cM, as real IBD callers report them. A sex-specific meiosis draws its crossovers on its own
    map (Poisson counts with mean its chromosome lengths in Morgans, positions uniform in its
    cM) and places them on the shared axis through the piecewise-linear correspondence between
    the two maps at the sites (and the chromosome ends). Between adjacent sites the
    probability of a crossover is therefore exactly that of the sex-specific map.

    **One stored form, three inputs.** The map always stores ``pos_cm_female`` and
    ``pos_cm_male`` per site (with lengths per chromosome), and ``pos_cm`` is their mean. They
    can be given (a) directly, as separate female and male maps (`with_sex_maps`,
    `from_arrays`, `from_genetic_maps`, `io.load_genetic_maps`); (b) as the sex-averaged map
    plus a female-to-male ratio per interval between adjacent sites (`with_sex_ratios`; the
    inverse is `sex_ratios`); or (c) as one constant ratio (``sex_ratio_fm``,
    `with_sex_ratio`), which is also remembered, so the draw can skip the move between axes
    and `to_dict` stays a short recipe.

    **Crossover interference.** ``interference_nu`` (default None) selects the meiosis model.
    None is Haldane's: on each chromosome the crossovers are a Poisson process (no
    interference), and the draws are those of a map without the field. A positive ``nu``
    gives the gamma-renewal chiasma model of `draw_transmission` (the chi-square model for
    integer ``nu``): chiasmata at 2 per Morgan with gamma(``nu``) spacings, each passed to the
    gamete with probability 1/2. The map lengths, and so the mean number of crossovers, are
    unchanged; only their spacing is. ``nu = 1`` is Haldane's model drawn another way; human
    estimates are about 2 to 5 (D-0145 uses 4 for the UK-like profiles). The recombination
    fraction at distance ``d`` is then `recombination_fraction(d, nu)` instead of Haldane's
    ``(1 - exp(-2 d)) / 2``. Set it with `with_interference`; on a sex-specific map the same
    ``nu`` applies to both sexes, each on its own map.
    """

    chrom: np.ndarray
    pos_bp: np.ndarray
    pos_cm: np.ndarray
    chrom_cm: np.ndarray
    unlinked: bool = False
    pos_cm_female: np.ndarray | None = None
    pos_cm_male: np.ndarray | None = None
    chrom_cm_female: np.ndarray | None = None
    chrom_cm_male: np.ndarray | None = None
    sex_ratio_fm: float | None = None
    interference_nu: float | None = None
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
        set_(self, "interference_nu", _check_nu(self.interference_nu, self.unlinked))
        self._init_sex_maps(chrom, pos_cm, chrom_cm)

    def _init_sex_maps(self, chrom: np.ndarray, pos_cm: np.ndarray, chrom_cm: np.ndarray) -> None:
        """Validate and store the optional sex-specific maps (see the class notes)."""
        set_ = object.__setattr__
        set_(self, "_sex_scale", None)
        set_(self, "_sex_knots", {})
        arrays = (self.pos_cm_female, self.pos_cm_male, self.chrom_cm_female, self.chrom_cm_male)
        ratio = self.sex_ratio_fm
        if ratio is None and all(a is None for a in arrays):
            return
        if self.unlinked:
            raise ValueError("an unlinked map cannot have sex-specific maps (no crossovers)")
        if ratio is not None:
            if any(a is not None for a in arrays):
                raise ValueError("give either sex_ratio_fm or the sex-specific arrays, not both")
            ratio = float(ratio)
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError("sex_ratio_fm must be finite and positive")
            scale = (2.0 * ratio / (1.0 + ratio), 2.0 / (1.0 + ratio))
            set_(self, "sex_ratio_fm", ratio)
            set_(self, "_sex_scale", scale)
            pos = [pos_cm * scale[0], pos_cm * scale[1]]
            lengths = [chrom_cm * scale[0], chrom_cm * scale[1]]
        else:
            if self.pos_cm_female is None or self.pos_cm_male is None:
                raise ValueError("give both pos_cm_female and pos_cm_male")
            same = chrom[1:] == chrom[:-1]
            n_chrom = chrom_cm.shape[0]
            pos, lengths = [], []
            for sex, p_in, l_in in ((SEXES[0], self.pos_cm_female, self.chrom_cm_female),
                                    (SEXES[1], self.pos_cm_male, self.chrom_cm_male)):
                p = np.array(p_in, dtype=np.float64, copy=True).reshape(-1)
                if p.shape[0] != chrom.shape[0]:
                    raise ValueError(f"pos_cm_{sex} must have one entry per site")
                if not np.all(np.isfinite(p)) or np.any(p < 0):
                    raise ValueError(f"pos_cm_{sex} must be finite and non-negative")
                if np.any(np.diff(p)[same] < 0):
                    raise ValueError(f"pos_cm_{sex} must be non-decreasing within a chromosome")
                if l_in is None:
                    length = None
                else:
                    length = np.array(l_in, dtype=np.float64, copy=True).reshape(-1)
                    if length.shape[0] != n_chrom:
                        raise ValueError(f"chrom_cm_{sex} must have one entry per chromosome")
                    if not np.all(np.isfinite(length)) or np.any(length < 0):
                        raise ValueError(f"chrom_cm_{sex} must be finite and non-negative")
                    if np.any(p > length[chrom] * (1 + 1e-12) + 1e-12):
                        raise ValueError(f"chrom_cm_{sex} must be at least the last pos_cm_{sex} "
                                         "of each chromosome")
                pos.append(p)
                lengths.append(length)
            if not np.allclose((pos[0] + pos[1]) / 2, pos_cm, rtol=1e-9, atol=1e-9):
                raise ValueError("pos_cm must be the mean of pos_cm_female and pos_cm_male "
                                 "(build the map with from_arrays(..., pos_cm=None) to take it)")
            if lengths[0] is None or lengths[1] is None:
                tail_share = self._tail_share(pos[0], pos[1], pos_cm)
                _, tail = _increments(pos_cm, chrom_cm, self._site_offsets)
                last = np.maximum(self._site_offsets[1:] - 1, 0)
                has = self._site_offsets[1:] > self._site_offsets[:-1]
                for k, share in ((0, tail_share), (1, 2.0 - tail_share)):
                    if lengths[k] is None:
                        lengths[k] = np.where(has, pos[k][last], 0.0) + tail * share
            if not np.allclose((lengths[0] + lengths[1]) / 2, chrom_cm, rtol=1e-9, atol=1e-9):
                raise ValueError("chrom_cm must be the mean of chrom_cm_female and chrom_cm_male")
        set_(self, "pos_cm_female", _readonly(pos[0]))
        set_(self, "pos_cm_male", _readonly(pos[1]))
        set_(self, "chrom_cm_female", _readonly(lengths[0]))
        set_(self, "chrom_cm_male", _readonly(lengths[1]))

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

    # -- sex-specific maps ------------------------------------------------------------------

    @property
    def sex_specific(self) -> bool:
        """Whether meioses draw crossovers on sex-specific maps (see the class notes)."""
        return self.pos_cm_female is not None

    @staticmethod
    def _sex_index(sex) -> int:
        if isinstance(sex, str):
            if sex not in SEXES:
                raise ValueError(f"sex must be one of {SEXES} (or 0/1), got {sex!r}")
            return SEXES.index(sex)
        if sex in (0, 1) and not isinstance(sex, bool):
            return int(sex)
        raise ValueError(f"sex must be one of {SEXES} (or 0/1), got {sex!r}")

    def sex_map(self, sex) -> tuple[np.ndarray, np.ndarray]:
        """``(pos_cm, chrom_cm)`` of the map a ``sex`` (``"female"``/``"male"`` or 0/1)
        parent's meioses use: the sex-specific map, or the sex-averaged one when the map has none."""
        k = self._sex_index(sex)
        if not self.sex_specific:
            return self.pos_cm, self.chrom_cm
        if k == 0:
            return self.pos_cm_female, self.chrom_cm_female
        return self.pos_cm_male, self.chrom_cm_male

    def sex_morgans(self, sex) -> float:
        """Total map length in Morgans of a ``sex`` parent's meioses (0.0 when unlinked); the
        expected number of crossovers per such meiosis."""
        if self.unlinked:
            return 0.0
        return float(self.sex_map(sex)[1].sum()) / 100.0

    def with_sex_ratio(self, ratio_fm: float = 1.6) -> "GenomeMap":
        """This map with proportional sex-specific maps: the female map ``ratio_fm`` times the
        male one, their mean the sex-averaged map (``sex_ratio_fm``). About 1.6 genome-wide in
        humans (Kong et al. 2010; Bherer et al. 2017). A map made by a named constructor keeps
        its recipe, so `to_dict` writes the call plus ``sex_ratio_fm``."""
        base = self.sex_averaged()
        out = GenomeMap(base.chrom, base.pos_bp, base.pos_cm, base.chrom_cm,
                        unlinked=base.unlinked, sex_ratio_fm=ratio_fm,
                        interference_nu=self.interference_nu)
        recipe = getattr(base, "_recipe", None)
        if recipe is not None:
            out._with_recipe(**recipe)
        return out

    def with_sex_maps(self, pos_cm_female, pos_cm_male, chrom_cm_female=None,
                      chrom_cm_male=None) -> "GenomeMap":
        """This map with the given sex-specific positions (and lengths; see the class); its
        ``pos_cm`` must be their mean. Form (a) of the class notes."""
        return GenomeMap(self.chrom, self.pos_bp, self.pos_cm, self.chrom_cm,
                         unlinked=self.unlinked, pos_cm_female=pos_cm_female,
                         pos_cm_male=pos_cm_male, chrom_cm_female=chrom_cm_female,
                         chrom_cm_male=chrom_cm_male, interference_nu=self.interference_nu)

    def _tail_share(self, pf: np.ndarray, pm: np.ndarray, pa: np.ndarray) -> np.ndarray:
        """(C,) female share (``2 r / (1 + r)``) of each chromosome's last interval of positive
        length, 1 where there is none (the default split of the tails)."""
        off = self._site_offsets
        out = np.ones(off.shape[0] - 1)
        df, _ = _increments(pf, np.zeros(off.shape[0] - 1), off)
        da, _ = _increments(pa, np.zeros(off.shape[0] - 1), off)
        for c in range(out.shape[0]):
            pos = np.flatnonzero(da[off[c]:off[c + 1]] > 0)
            if pos.size:
                i = off[c] + pos[-1]
                out[c] = df[i] / da[i]
        return out

    def with_sex_ratios(self, ratio_fm, tail_ratio_fm=None) -> "GenomeMap":
        """This map (taken as the sex-averaged map) with sex-specific maps given by a local
        female-to-male ratio per interval (form (b) of the class notes).

        Parameters
        ----------
        ratio_fm : (M,) float
            Entry ``i`` is the ratio of the female to the male recombination rate on site
            ``i``'s interval: from the previous site of its chromosome (or the chromosome's
            start, for its first site) to site ``i``. Rates, not cumulative positions: the
            interval's sex-averaged length ``d`` is split into ``d * 2r/(1+r)`` female and
            ``d * 2/(1+r)`` male cM, so the two maps average to this one interval by interval.
            ``r`` may be 0 or ``inf`` (no recombination in one sex). On an interval of
            sex-averaged length 0 (no recombination in either map) the ratio has no effect and
            any value, NaN included, is accepted.
        tail_ratio_fm : (C,) float, optional
            The ratio on each chromosome's tail (its last site to its end). Default: that of the
            chromosome's last interval of positive length (1 if none).
        """
        if self.unlinked:
            # it would return a linked map of length 0 (audit batch 5, #32)
            raise ValueError("an unlinked map cannot have sex-specific maps (no crossovers)")
        base = self.sex_averaged()
        r = np.asarray(ratio_fm, dtype=np.float64).reshape(-1)
        if r.shape[0] != self.n_sites:
            raise ValueError("ratio_fm must have one entry per site (its interval)")
        d, tail = _increments(base.pos_cm, base.chrom_cm, self._site_offsets)
        pos = d > 0
        if np.any(np.isnan(r[pos]) | (r[pos] < 0)):
            raise ValueError("ratio_fm must be >= 0 (or inf) on intervals of positive length")
        share = np.where(pos, _female_share(np.where(pos, r, 1.0)), 1.0)
        if tail_ratio_fm is None:
            off = self._site_offsets
            tshare = np.ones(self.n_chrom)
            for c in range(self.n_chrom):
                k = np.flatnonzero(pos[off[c]:off[c + 1]])
                if k.size:
                    tshare[c] = share[off[c] + k[-1]]
        else:
            t = np.asarray(tail_ratio_fm, dtype=np.float64).reshape(-1)
            if t.shape[0] != self.n_chrom:
                raise ValueError("tail_ratio_fm must have one entry per chromosome")
            tpos = tail > 0
            if np.any(np.isnan(t[tpos]) | (t[tpos] < 0)):
                raise ValueError("tail_ratio_fm must be >= 0 (or inf) on tails of positive length")
            tshare = np.where(tpos, _female_share(np.where(tpos, t, 1.0)), 1.0)
        # female = average + half the female-minus-male increments, cumulated per chromosome:
        # the mean of the two maps is then the average map exactly (up to rounding)
        half = d * (share - 1.0)
        dev = np.empty_like(half)
        off = self._site_offsets
        for c in range(self.n_chrom):
            dev[off[c]:off[c + 1]] = np.cumsum(half[off[c]:off[c + 1]])
        last = np.maximum(off[1:] - 1, 0)
        has = off[1:] > off[:-1]
        tdev = np.where(has, dev[last], 0.0) + tail * (tshare - 1.0)
        pf = np.maximum(base.pos_cm + dev, 0.0)
        pm = np.maximum(base.pos_cm - dev, 0.0)
        return GenomeMap(base.chrom, base.pos_bp, base.pos_cm, base.chrom_cm,
                         pos_cm_female=pf, pos_cm_male=pm,
                         chrom_cm_female=np.maximum(base.chrom_cm + tdev, 0.0),
                         chrom_cm_male=np.maximum(base.chrom_cm - tdev, 0.0),
                         interference_nu=self.interference_nu)

    def sex_ratios(self) -> tuple[np.ndarray, np.ndarray]:
        """``(ratio_fm, tail_ratio_fm)``: the local female-to-male ratio of every site's interval
        (M,) and of every chromosome's tail (C,), the inverse of `with_sex_ratios`.

        ``inf`` where only the male interval has length 0, NaN where both have length 0 (no
        recombination in either map, so no ratio; `with_sex_ratios` accepts it there). All 1
        on a map without sex-specific maps.
        """
        if not self.sex_specific:
            return np.ones(self.n_sites), np.ones(self.n_chrom)
        off = self._site_offsets
        df, tf = _increments(np.asarray(self.pos_cm_female), self.chrom_cm_female, off)
        dm, tm = _increments(np.asarray(self.pos_cm_male), self.chrom_cm_male, off)
        return _local_ratio(df, dm), _local_ratio(tf, tm)

    def sex_averaged(self) -> "GenomeMap":
        """This map without its sex-specific maps (itself when it has none); its crossover
        interference (`interference_nu`) is kept."""
        if not self.sex_specific:
            return self
        out = GenomeMap(self.chrom, self.pos_bp, self.pos_cm, self.chrom_cm,
                        unlinked=self.unlinked, interference_nu=self.interference_nu)
        recipe = getattr(self, "_recipe", None)
        if recipe is not None:
            out._with_recipe(**recipe)
        return out

    def with_interference(self, nu: float | None) -> "GenomeMap":
        """This map with the gamma-renewal crossover interference of shape ``nu`` (see the class
        notes), or without interference (Haldane's meiosis) for ``nu = None``. Everything else,
        the recipe of a named constructor included, is kept."""
        nu = _check_nu(nu, self.unlinked)
        if nu == self.interference_nu:
            return self
        out = copy.copy(self)
        object.__setattr__(out, "interference_nu", nu)
        object.__setattr__(out, "_sex_knots", {})
        return out

    def to_sex_cm(self, sex, chrom, pos_cm) -> np.ndarray:
        """Positions on the ``sex`` parent's map of sex-averaged positions ``pos_cm`` (cM from
        the start of chromosomes ``chrom``): piecewise linear between the sites, as meioses
        place crossovers. Unchanged on a map without sex-specific maps; where the sex-averaged
        map is flat the leftmost matching position is returned."""
        k = self._sex_index(sex)
        chrom = np.asarray(chrom, dtype=np.int64)
        pos = np.asarray(pos_cm, dtype=np.float64)
        if not self.sex_specific:
            return pos.copy()
        if self._sex_scale is not None:
            return pos * self._sex_scale[k]
        x, y, x_off, y_off, _, _ = self._sex_axis(k)
        g = y_off[chrom] + pos
        j = np.clip(np.searchsorted(y, g, side="left"), 1, y.shape[0] - 1)
        y0, y1, x0, x1 = y[j - 1], y[j], x[j - 1], x[j]
        t = np.divide(g - y0, y1 - y0, out=np.zeros_like(g), where=y1 > y0)
        return x0 + t * (x1 - x0) - x_off[chrom]

    def _sex_axis(self, sex: int):
        """Knots mapping a ``sex`` meiosis's crossovers onto the sex-averaged axis, or None when
        the map is proportional (`sex_ratio_fm`: a crossover's fraction of its chromosome is
        the same on both maps).

        Returns ``(x, y, x_off, y_off, x_len, y_len)``: the chromosomes laid end to end, ``x``
        the sex-specific and ``y`` the sex-averaged cumulative cM of the knots (each
        chromosome's start, its sites and its end), ``*_off`` (C,) the chromosome starts and
        ``*_len`` (C,) the lengths.
        """
        if self._sex_scale is not None:
            return None
        hit = self._sex_knots.get(sex)
        if hit is not None:
            return hit
        pos_s, len_s = self.sex_map(sex)
        off = self._site_offsets
        x_off = np.concatenate([[0.0], np.cumsum(len_s)[:-1]])
        y_off = np.concatenate([[0.0], np.cumsum(self.chrom_cm)[:-1]])
        xs, ys = [], []
        for c in range(self.n_chrom):
            a, b = off[c], off[c + 1]
            xs.append([x_off[c]]); xs.append(x_off[c] + pos_s[a:b]); xs.append([x_off[c] + len_s[c]])
            ys.append([y_off[c]]); ys.append(y_off[c] + self.pos_cm[a:b])
            ys.append([y_off[c] + self.chrom_cm[c]])
        x = np.maximum.accumulate(np.concatenate(xs))   # guard against round-off reversals
        y = np.maximum.accumulate(np.concatenate(ys))
        out = (x, y, x_off, y_off, np.asarray(len_s, dtype=np.float64),
               np.asarray(self.chrom_cm, dtype=np.float64))
        self._sex_knots[sex] = out
        return out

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
    def from_arrays(cls, chrom, pos_bp, pos_cm=None, chrom_cm=None, *, pos_cm_female=None,
                    pos_cm_male=None, chrom_cm_female=None, chrom_cm_male=None,
                    sex_ratio_fm=None) -> "GenomeMap":
        """Build a map from arrays, in any of the forms of the class notes.

        ``pos_cm`` defaults to the mean of ``pos_cm_female`` and ``pos_cm_male`` (form (a));
        ``chrom_cm`` (and ``chrom_cm_female``/``chrom_cm_male`` when their positions are
        given) default to each chromosome's last position. ``sex_ratio_fm`` is a number (form
        (c)) or an (M,) array of ratios per interval (form (b), `with_sex_ratios`).
        """
        chrom = np.asarray(chrom)
        if pos_cm is None:
            if pos_cm_female is None or pos_cm_male is None:
                raise ValueError("give pos_cm, or pos_cm_female and pos_cm_male")
            pos_cm = (np.asarray(pos_cm_female, dtype=np.float64)
                      + np.asarray(pos_cm_male, dtype=np.float64)) / 2
        pos_cm = np.asarray(pos_cm, dtype=np.float64)
        if sex_ratio_fm is not None and np.ndim(sex_ratio_fm) > 0:
            base = cls.from_arrays(chrom, pos_bp, pos_cm, chrom_cm)
            return base.with_sex_ratios(sex_ratio_fm)

        def last(p):
            if chrom.size == 0:
                raise ValueError("cannot infer chromosome lengths from no sites")
            out = np.zeros(int(chrom.max()) + 1)
            np.maximum.at(out, chrom.astype(np.int64), np.asarray(p, dtype=np.float64))
            return out

        if pos_cm_female is not None and chrom_cm_female is None:
            chrom_cm_female = last(pos_cm_female)
        if pos_cm_male is not None and chrom_cm_male is None:
            chrom_cm_male = last(pos_cm_male)
        if chrom_cm is None:
            chrom_cm = (last(pos_cm) if chrom_cm_female is None or chrom_cm_male is None
                        else (np.asarray(chrom_cm_female, dtype=np.float64)
                              + np.asarray(chrom_cm_male, dtype=np.float64)) / 2)
        return cls(chrom, pos_bp, pos_cm, chrom_cm, pos_cm_female=pos_cm_female,
                   pos_cm_male=pos_cm_male, chrom_cm_female=chrom_cm_female,
                   chrom_cm_male=chrom_cm_male, sex_ratio_fm=sex_ratio_fm)

    @classmethod
    def from_genetic_maps(cls, average=None, female=None, male=None, *, n_sites=None,
                          sites=None) -> "GenomeMap":
        """A map whose genetic positions are read off published genetic maps.

        Parameters
        ----------
        average, female, male : list of (pos_bp, cm) pairs, optional
            Per chromosome (in order; chromosome ``c`` is the ``c``-th entry), a genetic map as
            knots: physical positions (increasing) and cumulative cM (non-decreasing), e.g. the
            ``pos`` and ``cM`` columns of Bherer et al. (2017) or HapMap II. Positions between
            knots are interpolated linearly in bp and clamped outside them. Give ``average``
            alone for a sex-averaged map, or ``female`` and ``male`` (not ``average``) for a
            sex-specific one, whose sex-averaged map is then their mean.
        n_sites : int, optional
            Place this many sites evenly in bp over each chromosome's knot range, allocated to
            chromosomes in proportion to the ranges' bp lengths (as `human_like`).
        sites : (chrom, pos_bp) pair of arrays, optional
            Place sites at these positions instead (chromosome indices into the lists, sorted).

        Chromosome lengths are the maps' cM at the end of the knot range; positions are the
        maps' cM values (published maps start near 0 at the first marker).
        """
        given = [m for m in (average, female, male) if m is not None]
        if not given:
            raise ValueError("give average, or female and male")
        if (female is None) != (male is None):
            raise ValueError("give both female and male maps, or neither")
        if female is not None and average is not None:
            raise ValueError("with female and male maps the sex-averaged map is their mean; "
                             "do not give average")
        n_chrom = len(given[0])
        if any(len(m) != n_chrom for m in given):
            raise ValueError("every map must have the same number of chromosomes")
        knots = [[(np.asarray(b, dtype=np.int64), np.asarray(c, dtype=np.float64))
                  for b, c in m] for m in given]
        lo = np.array([min(k[c][0][0] for k in knots) for c in range(n_chrom)], dtype=np.int64)
        hi = np.array([max(k[c][0][-1] for k in knots) for c in range(n_chrom)], dtype=np.int64)
        if (n_sites is None) == (sites is None):
            raise ValueError("give exactly one of n_sites and sites")
        if sites is not None:
            chrom = np.asarray(sites[0], dtype=np.int64)
            pos_bp = np.asarray(sites[1], dtype=np.int64)
        else:
            n_sites = int(n_sites)
            if n_sites < 1:
                raise ValueError("n_sites must be positive")
            span = (hi - lo).astype(np.float64)
            share = n_sites * span / span.sum()
            per = np.floor(share).astype(np.int64)
            rest = n_sites - int(per.sum())
            per[np.argsort(-(share - per), kind="stable")[:rest]] += 1
            chrom = np.repeat(np.arange(n_chrom, dtype=np.int64), per)
            k = np.arange(n_sites) - np.repeat(np.cumsum(per) - per, per)
            frac = (k + 0.5) / np.repeat(np.maximum(per, 1), per)
            pos_bp = lo[chrom] + np.floor(frac * span[chrom]).astype(np.int64)

        def at(m):
            pos = np.empty(chrom.shape[0])
            length = np.empty(n_chrom)
            for c, (b, cm) in enumerate(m):
                sel = chrom == c
                pos[sel] = np.interp(pos_bp[sel], b, cm)
                length[c] = np.interp(hi[c], b, cm)
            return np.maximum(pos, 0.0), np.maximum(length, 0.0)

        sex = {}
        if female is not None:
            (pf, lf), (pm, lm) = at(female), at(male)
            sex = {"pos_cm_female": pf, "pos_cm_male": pm, "chrom_cm_female": lf,
                   "chrom_cm_male": lm}
        if average is not None:
            pos_cm, chrom_cm = at(average)
            chrom_cm = np.maximum(chrom_cm, [pos_cm[chrom == c].max(initial=0.0)
                                             for c in range(n_chrom)])
        else:
            pos_cm, chrom_cm = (pf + pm) / 2.0, (lf + lm) / 2.0
        return cls(chrom, pos_bp, pos_cm, chrom_cm, **sex)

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
        if self._sex_scale is not None:
            sex = {"sex_ratio_fm": self.sex_ratio_fm}
        elif self.sex_specific:
            sex = {"pos_cm_female": self.pos_cm_female[idx], "pos_cm_male": self.pos_cm_male[idx],
                   "chrom_cm_female": self.chrom_cm_female, "chrom_cm_male": self.chrom_cm_male}
        else:
            sex = {}
        return GenomeMap(self.chrom[idx], self.pos_bp[idx], self.pos_cm[idx], self.chrom_cm,
                         unlinked=self.unlinked, interference_nu=self.interference_nu, **sex)

    # -- plain-JSON form ---------------------------------------------------------------------

    def _with_recipe(self, **recipe) -> "GenomeMap":
        object.__setattr__(self, "_recipe", recipe)
        return self

    def to_dict(self) -> dict:
        """Plain-JSON form, inverse of `from_dict`.

        A map made by `uniform`, `human_like` or `unlinked_sites` is written as that call
        (``{"kind": "uniform", "n_sites": ..., ...}``); any other map as its arrays
        (``{"kind": "arrays", "chrom": [...], "pos_bp": [...], "pos_cm": [...],
        "chrom_cm": [...], "unlinked": ...}``). A sex-specific map adds ``"sex_ratio_fm"``
        (proportional maps) or, for arrays, ``"pos_cm_female"``, ``"pos_cm_male"``,
        ``"chrom_cm_female"`` and ``"chrom_cm_male"``; a map without them writes neither. A map
        with crossover interference adds ``"interference_nu"`` (written only when set).
        """
        recipe = getattr(self, "_recipe", None)
        if recipe is not None and (not self.sex_specific or self._sex_scale is not None):
            out = dict(recipe)
            if self.sex_specific:
                out["sex_ratio_fm"] = self.sex_ratio_fm
            if self.interference_nu is not None:
                out["interference_nu"] = self.interference_nu
            return out
        out = {"kind": "arrays", "chrom": self.chrom.tolist(), "pos_bp": self.pos_bp.tolist(),
               "pos_cm": self.pos_cm.tolist(), "chrom_cm": self.chrom_cm.tolist(),
               "unlinked": bool(self.unlinked)}
        if self._sex_scale is not None:
            out["sex_ratio_fm"] = self.sex_ratio_fm
        elif self.sex_specific:
            for k in ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male"):
                out[k] = getattr(self, k).tolist()
        if self.interference_nu is not None:
            out["interference_nu"] = self.interference_nu
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "GenomeMap":
        """Rebuild a map from `to_dict`'s output."""
        d = dict(data)
        kind = d.pop("kind", "arrays")
        ratio = d.pop("sex_ratio_fm", None)
        nu = d.pop("interference_nu", None)
        if kind in ("uniform", "human_like", "unlinked_sites"):
            mp = getattr(cls, kind)(**d)
            mp = mp if ratio is None else mp.with_sex_ratio(ratio)
            return mp.with_interference(nu)
        if kind == "arrays":
            sex = {k: np.asarray(d[k], dtype=np.float64) for k in
                   ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male") if k in d}
            return cls(np.asarray(d["chrom"], dtype=np.int64), np.asarray(d["pos_bp"], dtype=np.int64),
                       np.asarray(d["pos_cm"], dtype=np.float64),
                       np.asarray(d["chrom_cm"], dtype=np.float64),
                       unlinked=bool(d.get("unlinked", False)), sex_ratio_fm=ratio,
                       interference_nu=nu, **sex)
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
                and np.array_equal(self.chrom_cm, other.chrom_cm)
                and self.sex_ratio_fm == other.sex_ratio_fm
                and self.interference_nu == other.interference_nu
                and self.sex_specific == other.sex_specific
                and (not self.sex_specific or all(
                    np.array_equal(getattr(self, k), getattr(other, k)) for k in
                    ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male"))))

    def __repr__(self) -> str:
        kind = "unlinked" if self.unlinked else f"{self.morgans:.4g} Morgans"
        if self.sex_specific:
            kind += (f" (female {self.sex_morgans(0):.4g}, male {self.sex_morgans(1):.4g})")
        if self.interference_nu is not None:
            kind += f", interference nu={self.interference_nu:g}"
        return f"GenomeMap(n_sites={self.n_sites}, n_chrom={self.n_chrom}, {kind})"
