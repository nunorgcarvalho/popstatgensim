"""Founders container, the generator base class and shared block-wise sampling machinery.

Generation streams over sites. Frequencies are drawn in fixed chunks of ``_CHUNK`` sites (so the
frequencies a spec draws do not depend on the number of founders). Alleles come from 32-bit
uniforms laid out in *stream blocks*: consecutive runs of ``_block_width(2 n)`` sites whose
uniforms are drawn row-major (all sites of haplotype 0, then haplotype 1, ...). That layout
fixes which uniform decides which allele, so it never changes; how the work is scheduled does.
`_draw_alleles` fills the store in tiles: a slab of rows across a group of consecutive stream
blocks, drawing each block's slab of uniforms (a contiguous piece of its stream) and
thresholding, bit packing, counting and storing it in one compiled pass. Each tile writes
whole bytes of a few rows, so the cost per allele does not grow with the number of founders,
and the uniforms held at a time stay small (``_SLAB_DRAWS``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from ..core.errors import MissingDataError
from ..core.spec import Spec
from ..genome.founders import PACK_THRESHOLD, FounderHaplotypes
from ..genome.map import GenomeMap

__all__ = ["Founders", "FounderSpec", "NoAlleles"]

#: Sites per frequency chunk. Fixed, so drawn frequencies do not depend on the founder count.
_CHUNK = 4096
#: Sets the stream block width (`_block_width`), which fixes the random stream's layout, and
#: bounds the temporaries of `Copying`'s blocks and of `Founders.deme_freq`.
_BLOCK_BYTES = 2**27
#: Sites a tile spans (consecutive stream blocks drawn together over one slab of rows). Tiles
#: are also the unit of work of the threaded draw. Measured at 1,000,000 haplotypes: 128 sites
#: (one stream block there) is as fast serially as 512 and 3.3x faster on 4 threads (512: 1.8x;
#: 2048: slower than serial).
_TILE_SITES = 128
#: Version of the rule that turns (spec, map, seed, stream key) into founder alleles. Saved
#: founder recipes (`io.population`) record it; bump it whenever a spec would draw different
#: alleles from the same seed, so old recipes are refused instead of regenerated differently.
FOUNDER_STREAM_VERSION = 1
#: Uniforms drawn per call: a slab has ``_SLAB_DRAWS // w`` rows for stream blocks of ``w`` sites.
_SLAB_DRAWS = 2**18

_TWO32 = 4294967296.0


# ---------------------------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------------------------

@dataclass
class Founders:
    """Founder haplotypes with their group labels (design section 6.1).

    Attributes
    ----------
    haplotypes : FounderHaplotypes
        ``(2*n, M)`` alleles; rows ``2*i`` and ``2*i+1`` are the two haplotypes of founder ``i``.
    deme : (n,) int32
        Leaf-group (deme) index of each founder, 0 when unstructured.
    deme_names : list of str
        Name of each deme index (at least ``deme.max() + 1`` entries).
    freq : (M,) float64
        Reference allele frequency ``p0`` of allele 1, used for centering and effect-size
        calibration. For a founder model it is the model's root (ancestral) frequency, the one
        drawn from ``afs``, not a count over the drawn alleles (user decisions D-0099, D-0101):
        for `Independent` the frequency every allele is drawn from; for `Structured` (admixed
        founders included) the frequency at the root of the tree, from which the demes drift;
        for `Copying` that of its base model, from which the panels are drawn. `FromArrays`
        (given genotypes) has no model, so ``freq`` is the realized frequency there. For
        founders from the long time scale (`Coalescent`, `TreeSequence`) it is the frequency
        realized in the founders, who are the whole population at the hand-off (D-0144,
        D-0148). The realized frequency is `realized_freq`.
    attrs : dict of str -> (n,) array
        Optional per-founder columns, e.g. ``"x"``, ``"y"`` (grid coordinates) or
        ``"ancestry_<deme name>"`` (admixture proportions).
    site_attrs : dict of str -> (M,) array
        Optional per-site columns, e.g. ``"switch_rate"`` from `Copying` (switches per Morgan of
        the copying process at each site).
    """

    haplotypes: FounderHaplotypes
    deme: np.ndarray
    deme_names: list[str]
    freq: np.ndarray
    attrs: dict[str, np.ndarray] = field(default_factory=dict)
    site_attrs: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.haplotypes, FounderHaplotypes):
            raise TypeError("haplotypes must be a FounderHaplotypes")
        k = self.haplotypes.n_haplotypes
        if k % 2:
            raise ValueError(f"need an even number of founder haplotypes (2 per founder), got {k}")
        n = k // 2
        deme = np.asarray(self.deme)
        if deme.shape != (n,) or (deme.size and deme.dtype.kind not in "iu"):
            raise ValueError(f"deme must be an (n,) = ({n},) integer array")
        deme = deme.astype(np.int32)
        names = [str(s) for s in self.deme_names]
        if deme.size and (deme.min() < 0 or deme.max() >= len(names)):
            raise ValueError("deme labels must index deme_names")
        freq = np.asarray(self.freq, dtype=np.float64)
        if freq.shape != (self.haplotypes.n_sites,):
            raise ValueError(f"freq must have shape ({self.haplotypes.n_sites},)")
        attrs = {}
        for name, values in dict(self.attrs).items():
            a = np.asarray(values)
            if a.ndim != 1 or a.shape[0] != n:
                raise ValueError(f"attrs[{name!r}] must be an (n,) = ({n},) array")
            attrs[str(name)] = a
        m = self.haplotypes.n_sites
        site_attrs = {}
        for name, values in dict(self.site_attrs).items():
            a = np.asarray(values)
            if a.ndim != 1 or a.shape[0] != m:
                raise ValueError(f"site_attrs[{name!r}] must be an (M,) = ({m},) array")
            site_attrs[str(name)] = a
        self.deme, self.deme_names, self.freq = deme, names, freq
        self.attrs, self.site_attrs = attrs, site_attrs

    def realized_freq(self, sites=None) -> np.ndarray:
        """Realized frequency of allele 1 over all founder haplotypes, pooled over demes.

        ``sites`` is None (every site) or an int array; returns float64 of that length. Counted
        from the alleles each call, for diagnostics and tests; the reference frequency used for
        centering and effect sizes is `freq` (``p0``). Founders drawn on demand
        (`founders.lazy`) count only the stream blocks holding the sites asked for.
        """
        return np.asarray(self.haplotypes.allele_freq(sites), dtype=np.float64)

    @property
    def n(self) -> int:
        """Number of founders."""
        return self.haplotypes.n_haplotypes // 2

    @property
    def n_sites(self) -> int:
        """Number of sites ``M``."""
        return self.haplotypes.n_sites

    @property
    def n_demes(self) -> int:
        """Number of deme names."""
        return len(self.deme_names)

    def deme_freq(self, sites=None) -> np.ndarray:
        """Realized allele frequency within each deme: ``(n_demes, m)`` float64.

        ``sites`` is None (all), or an int array; demes without founders get NaN. Read in blocks
        of sites, so memory is bounded by the output.
        """
        hap_deme = np.repeat(self.deme, 2)
        counts = np.bincount(hap_deme, minlength=self.n_demes).astype(np.float64)
        idx = np.arange(self.n_sites) if sites is None else np.asarray(sites, dtype=np.int64)
        out = np.empty((self.n_demes, idx.size))
        step = max(8, _BLOCK_BYTES // (8 * max(self.haplotypes.n_haplotypes, 1)))
        for s in range(0, idx.size, step):
            a = self.haplotypes.take(idx[s:s + step]).astype(np.float64)
            sums = np.zeros((self.n_demes, a.shape[1]))
            np.add.at(sums, hap_deme, a)
            out[:, s:s + step] = sums
        with np.errstate(invalid="ignore", divide="ignore"):
            return out / counts[:, None]

    def __repr__(self) -> str:
        return (f"Founders(n={self.n}, n_sites={self.n_sites}, demes={self.n_demes}, "
                f"packed={self.haplotypes.packed}, attrs={sorted(self.attrs)}, "
                f"site_attrs={sorted(self.site_attrs)})")


# ---------------------------------------------------------------------------------------------
# Spec base classes
# ---------------------------------------------------------------------------------------------

class FounderSpec(Spec, abstract=True):
    """Base of founder generators: a spec whose `generate` draws a `Founders`.

    All randomness comes from the ``rng`` passed to `generate`. Generators that need several
    independent substreams take them with ``rng.spawn(k)`` (documented per class), so a spec
    gives the same founders for the same seed whatever else the caller draws.
    """

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        """Draw the founders on ``map``.

        Parameters
        ----------
        map : GenomeMap
        rng : numpy.random.Generator
        packed : bool or None
            Store the haplotypes bit-packed; None packs when ``2*n*M > 2**28``.
        """
        raise NotImplementedError

    def layout(self, rng: np.random.Generator) -> "Founders | None":
        """Who the founders are, without alleles: a `Founders` with the demes, deme names and
        attributes (coordinates, ancestry) that `generate` or `make` would give from the same
        ``rng``, holding no sites (`NoAlleles`). A population that skips the genome module
        (``Population(skip=...)``) uses it, so its pedigree is that of a full run. None when the
        spec cannot tell who its founders are without drawing them; the population then draws
        them in full and drops the alleles."""
        return None

    #: Whether the spec makes the genetic map itself (founders from a tree sequence, whose sites
    #: come out of the history) instead of filling a map it is given.
    supplies_map = False

    def make(self, genome, rng: np.random.Generator, *, lazy: bool = True,
             cache_bytes: int | None = None, **_) -> tuple[GenomeMap, Founders]:
        """The founders' map and the founders: the entry point a `Population` uses (design note
        ``deep_time_design.md`` 5.1).

        A spec that fills a given map (every frequency model, `Copying`, `FromArrays`) takes
        ``genome`` as that `GenomeMap` and returns it with ``generate``'s founders, drawn on
        demand (`founders.lazy`) when ``lazy`` and eligible; ``cache_bytes`` bounds the matrix
        on-demand founders keep (`founders.lazy.BULK_BYTES` when None). A spec that supplies
        its map (`supplies_map`: `Coalescent`, `TreeSequence`) takes ``genome`` as the genome
        slot, a site selection (`study.genome.Sites`), and builds the map from its sites.
        """
        if not isinstance(genome, GenomeMap):
            raise TypeError(f"{type(self).__name__} fills a given map: genome must be a GenomeMap, "
                            f"got {type(genome).__name__}")
        if lazy:
            from .lazy import BULK_BYTES, lazy_founders

            f = lazy_founders(self, genome, rng,
                              bulk_bytes=BULK_BYTES if cache_bytes is None else int(cache_bytes))
            if f is not None:
                return genome, f
        return genome, self.generate(genome, rng)


class NoAlleles(FounderHaplotypes):
    """Founder haplotypes without sites: the founders of a population that skips the genome
    module (`FounderSpec.layout`). It knows only the number of haplotypes; any read of alleles
    is an error."""

    def __init__(self, n_haplotypes: int) -> None:
        k = int(n_haplotypes)
        if k < 2 or k % 2:
            raise ValueError(f"need an even number (>= 2) of founder haplotypes, got {k}")
        self._n_haps, self._n_sites = k, 0
        self._bits = None
        self._alleles = np.zeros((k, 0), dtype=np.uint8)

    def block(self, start, stop, rows=None):
        raise MissingDataError("these founders have no alleles: the population skipped the "
                               "genome module")

    take = block

    def __repr__(self) -> str:
        return f"NoAlleles(n_haplotypes={self._n_haps})"


@dataclass
class _Layout:
    """Who the founders are: leaf founders grouped by deme index, then admixed founders."""

    leaf_n: np.ndarray                   # (L,) founders per leaf, by deme index
    deme_names: list[str]                # L names, plus "admixed" when there are admixed founders
    ancestry: np.ndarray | None = None   # (n_admixed, L) proportions of the admixed founders
    coords: np.ndarray | None = None     # (L, 2) leaf coordinates
    report_ancestry: bool = False

    @property
    def n_leaves(self) -> int:
        return int(self.leaf_n.shape[0])

    @property
    def n_admixed(self) -> int:
        return 0 if self.ancestry is None else int(self.ancestry.shape[0])

    @property
    def n(self) -> int:
        return int(self.leaf_n.sum()) + self.n_admixed

    def deme(self) -> np.ndarray:
        d = np.repeat(np.arange(self.n_leaves, dtype=np.int32), self.leaf_n)
        return np.concatenate([d, np.full(self.n_admixed, self.n_leaves, dtype=np.int32)])

    def hap_groups(self) -> list[tuple[int, int, int]]:
        """(row start, row stop, leaf) of the unadmixed haplotype rows, one entry per leaf."""
        ends = 2 * np.concatenate([[0], np.cumsum(self.leaf_n)])
        return [(int(ends[k]), int(ends[k + 1]), k) for k in range(self.n_leaves)]

    def hap_ancestry(self) -> tuple[int, np.ndarray] | None:
        """(first admixed haplotype row, (2*n_admixed, L) proportions per haplotype row)."""
        if not self.n_admixed:
            return None
        return 2 * int(self.leaf_n.sum()), np.repeat(self.ancestry, 2, axis=0)

    def founders(self, haplotypes: FounderHaplotypes, freq: np.ndarray,
                 site_attrs: dict | None = None) -> Founders:
        deme = self.deme()
        attrs: dict[str, np.ndarray] = {}
        if self.coords is not None:
            xy = np.full((self.n, 2), np.nan)
            m = deme < self.n_leaves
            xy[m] = self.coords[deme[m]]
            attrs["x"], attrs["y"] = xy[:, 0].copy(), xy[:, 1].copy()
        if self.report_ancestry:
            q = np.zeros((self.n, self.n_leaves))
            m = deme < self.n_leaves
            q[np.flatnonzero(m), deme[m]] = 1.0
            if self.n_admixed:
                q[~m] = self.ancestry
            for k in range(self.n_leaves):
                attrs[f"ancestry_{self.deme_names[k]}"] = q[:, k].copy()
        return Founders(haplotypes, deme, list(self.deme_names), freq, attrs, site_attrs or {})


class _FrequencyModel(FounderSpec, abstract=True):
    """A generator defined by per-leaf allele frequencies (sites independent given them).

    Subclasses implement ``_layout(rng)`` and ``_freq_chunks(n_sites, rng)``; `generate` draws
    every allele independently from its leaf's frequency (admixed founders: from the mixture of
    leaf frequencies given by their ancestry proportions). The founders' reference frequency
    ``freq`` is the root frequency (`root_freq`), not a count of alleles.

    Random substreams: ``rng.spawn(3)`` gives, in order, the layout stream (admixture
    proportions), the frequency stream and the allele stream. `Copying` spawns its own streams
    so that its first two children coincide with these, and a `Copying` over a base draws the
    same leaf frequencies as the base itself would with the same ``rng``.
    """

    def _layout(self, rng: np.random.Generator) -> _Layout:
        raise NotImplementedError

    def _freq_chunks(self, n_sites: int,
                     rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(root, leaves)`` for consecutive chunks of ``_CHUNK`` sites: the ``(c,)``
        root (ancestral) frequencies drawn from ``afs`` and the ``(L, c)`` leaf frequencies."""
        raise NotImplementedError

    def _leaf_freq(self, n_sites: int, rng: np.random.Generator,
                   roots: list | None = None) -> Iterator[np.ndarray]:
        """Yield ``(L, c)`` float64 leaf frequencies for consecutive chunks of ``_CHUNK`` sites;
        append each chunk's root frequencies to ``roots`` if given."""
        for root, leaves in self._freq_chunks(n_sites, rng):
            if roots is not None:
                roots.append(root)
            yield leaves

    def root_freq(self, n_sites: int, rng: np.random.Generator) -> np.ndarray:
        """Root (ancestral) frequencies, ``(M,)`` float64, as `generate` would draw them from
        ``rng`` (in the state described in `leaf_freq`): the founders' ``freq``."""
        _, r_freq, _ = rng.spawn(3)
        return np.concatenate([r for r, _ in self._freq_chunks(int(n_sites), r_freq)])

    def leaf_freq(self, n_sites: int, rng: np.random.Generator) -> np.ndarray:
        """All leaf frequencies, ``(L, M)`` float64, as `generate` would draw them from ``rng``.

        ``rng`` must be in the state the one given to `generate` was in (for example a fresh
        ``Streams.get("founders")``); the frequency substream is spawned from it.
        """
        _, r_freq, _ = rng.spawn(3)
        return np.concatenate(list(self._leaf_freq(int(n_sites), r_freq)), axis=1)

    def layout(self, rng: np.random.Generator) -> Founders:
        """The founders without alleles (see `FounderSpec.layout`): the layout stream is the
        first substream, as in `generate`."""
        layout = self._layout(rng.spawn(1)[0])
        return layout.founders(NoAlleles(2 * layout.n), np.zeros(0))

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        r_layout, r_freq, r_alleles = rng.spawn(3)
        return self._generate_from(map, self._layout(r_layout), r_freq, r_alleles, packed)

    def _generate_from(self, map: GenomeMap, layout: _Layout, r_freq: np.random.Generator,
                       r_alleles: np.random.Generator, packed: bool | None) -> Founders:
        """`generate` after the layout is drawn (shared with `founders.lazy`)."""
        roots: list[np.ndarray] = []
        haps, _ = _draw_alleles(r_alleles, self._leaf_freq(map.n_sites, r_freq, roots),
                                2 * layout.n, map.n_sites, layout.hap_groups(),
                                layout.hap_ancestry(), packed)
        return layout.founders(haps, _root(roots))


def _root(roots: list[np.ndarray]) -> np.ndarray:
    """The founders' reference frequency from the collected root chunks."""
    return np.clip(np.concatenate(roots).astype(np.float64), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Allele frequency spectra
# ---------------------------------------------------------------------------------------------

AFS_HELP = ("afs must be ('uniform', lo, hi), ('beta', a, b), ('neutral', maf_min), "
            "('spectrum', name) or an (M,) array of frequencies")


def check_afs(afs) -> None:
    """Validate an ``afs`` value (raises ValueError)."""
    if isinstance(afs, np.ndarray):
        if afs.ndim != 1 or afs.size == 0:
            raise ValueError("an explicit afs must be a non-empty 1-D array")
        if not np.all((afs >= 0) & (afs <= 1)):
            raise ValueError("explicit afs frequencies must lie in [0, 1]")
        return
    if not isinstance(afs, tuple) or not afs or not isinstance(afs[0], str):
        raise ValueError(AFS_HELP)
    kind, args = afs[0], afs[1:]
    if kind == "spectrum":
        if len(args) != 1 or not isinstance(args[0], str):
            raise ValueError("afs ('spectrum', name) needs the name of a shipped spectrum")
        from .spectra import allele_spectrum

        allele_spectrum(args[0])                # raises for an unknown name
        return
    if any(isinstance(a, str) for a in args):
        raise ValueError(AFS_HELP)
    if kind == "uniform":
        if len(args) != 2 or not 0 <= args[0] <= args[1] <= 1:
            raise ValueError("afs ('uniform', lo, hi) needs 0 <= lo <= hi <= 1")
    elif kind == "beta":
        if len(args) != 2 or min(args) <= 0:
            raise ValueError("afs ('beta', a, b) needs a > 0 and b > 0")
    elif kind == "neutral":
        if len(args) != 1 or not 0 < args[0] < 0.5:
            raise ValueError("afs ('neutral', maf_min) needs 0 < maf_min < 0.5")
    else:
        raise ValueError(AFS_HELP)


def draw_afs(afs, start: int, stop: int, rng: np.random.Generator) -> np.ndarray:
    """Root allele frequencies of sites ``start:stop`` (float64).

    ``("neutral", maf_min)`` draws the frequency ``x`` of allele 1 with density proportional to
    ``1/x`` on ``[maf_min, 1 - maf_min]`` (the standard neutral spectrum of a derived allele,
    truncated), by inversion: ``x = maf_min * ((1 - maf_min) / maf_min) ** u``. The folded
    (minor allele) spectrum is then proportional to ``1 / (q (1 - q))`` on ``[maf_min, 1/2]``,
    and allele 1 is the derived allele, the minor one more often than not.

    ``("spectrum", name)`` draws from a real array's binned MAF spectrum (`founders.spectra`):
    a bin by its share of sites, a MAF uniform within it, allele 1 minor with probability 1/2.
    """
    w = stop - start
    if isinstance(afs, np.ndarray):
        return np.asarray(afs[start:stop], dtype=np.float64)
    kind, args = afs[0], afs[1:]
    if kind == "uniform":
        return rng.uniform(args[0], args[1], size=w)
    if kind == "beta":
        return rng.beta(args[0], args[1], size=w)
    if kind == "spectrum":
        from .spectra import allele_spectrum

        return allele_spectrum(args[0]).draw(w, rng)
    lo = args[0]
    return lo * ((1.0 - lo) / lo) ** rng.random(w)


def check_afs_length(afs, n_sites: int) -> None:
    if isinstance(afs, np.ndarray) and afs.shape[0] != n_sites:
        raise ValueError(f"explicit afs has {afs.shape[0]} frequencies but the map has "
                         f"{n_sites} sites")


# ---------------------------------------------------------------------------------------------
# Block-wise sampling
# ---------------------------------------------------------------------------------------------

def _block_width(rows: int) -> int:
    """Sites per stream block: a power of two in [8, _CHUNK], ``rows * w * 8 <= _BLOCK_BYTES``.

    This width fixes the layout of the allele stream (see the module docstring), so changing it
    changes the founders drawn for a seed.
    """
    w = _CHUNK
    while w > 8 and rows * w * 8 > _BLOCK_BYTES:
        w //= 2
    return w


def _freq_blocks(chunks: Iterable[np.ndarray], w: int) -> Iterator[tuple[int, np.ndarray]]:
    """Split frequency chunks into blocks of ``w`` sites: yields (first site, (L, w') array)."""
    a = 0
    for p in chunks:
        for s in range(0, p.shape[1], w):
            blk = np.ascontiguousarray(p[:, s:s + w])
            yield a, blk
            a += blk.shape[1]


def _thresholds(p: np.ndarray) -> np.ndarray:
    """uint32 thresholds t with P(u < t) = floor(p 2^32) / 2^32 for uniform 32-bit u."""
    return np.minimum(np.floor(np.clip(p, 0.0, 1.0) * _TWO32), _TWO32 - 1).astype(np.uint32)


def _uniform_u32(rng: np.random.Generator, rows: int, w: int) -> np.ndarray:
    n = rows * w
    raw = rng.bit_generator.random_raw((n + 1) // 2)
    return raw.view(np.uint32)[:n].reshape(rows, w)


def _draw_block(rng: np.random.Generator, p: np.ndarray, rows: int,
                groups: list[tuple[int, int, int]],
                adm: tuple[int, np.ndarray] | None = None) -> np.ndarray:
    """Independent Bernoulli alleles for one block: ``(rows, w)`` uint8 (used for `Copying`'s
    panel; `_draw_alleles` draws the same alleles for the same stream, block by block).

    ``p`` is ``(L, w)`` leaf frequencies; rows ``r0:r1`` of each ``(r0, r1, leaf)`` in ``groups``
    use that leaf's frequencies; ``adm = (r0, q)`` gives rows ``r0:`` the per-row mixtures
    ``q @ p`` (``q`` is ``(rows - r0, L)``). Allele 1 is drawn when a uniform 32-bit integer is
    below ``floor(p * 2^32)`` (exactly 1 where ``p == 1``).
    """
    w = p.shape[1]
    u = _uniform_u32(rng, rows, w)
    out = np.empty((rows, w), dtype=np.uint8)
    t = _thresholds(p)
    full = p >= 1.0
    for r0, r1, leaf in groups:
        if r1 > r0:
            np.less(u[r0:r1], t[leaf], out=out[r0:r1])
            cols = np.flatnonzero(full[leaf])
            if cols.size:
                out[r0:r1, cols] = 1
    if adm is not None:
        r0, q = adm
        pi = np.clip(q @ p, 0.0, 1.0)
        np.less(u[r0:], _thresholds(pi), out=out[r0:])
        out[r0:][pi >= 1.0] = 1
    return out


def _new_store(rows: int, n_sites: int, packed: bool | None) -> tuple[bool, np.ndarray]:
    if packed is None:
        packed = rows * n_sites > PACK_THRESHOLD
    buf = (np.zeros((rows, (n_sites + 7) // 8), dtype=np.uint8) if packed
           else np.empty((rows, n_sites), dtype=np.uint8))
    return bool(packed), buf


def _finish_store(buf: np.ndarray, n_sites: int, packed: bool) -> FounderHaplotypes:
    if packed:
        return FounderHaplotypes.from_packed(buf, n_sites, copy=False)
    return FounderHaplotypes(buf, packed=False)


def _draw_threads() -> int:
    """Threads for the founder draw: numba's current thread count."""
    try:
        from numba import get_num_threads

        return max(1, int(get_num_threads()))
    except Exception:           # pragma: no cover
        return 1


def _can_jump(bg: np.random.BitGenerator) -> bool:
    """Whether ``bg.advance(n)`` skips exactly what ``bg.random_raw(n)`` would draw."""
    return type(bg) in (np.random.PCG64, np.random.PCG64DXSM)


def _draw_alleles(rng: np.random.Generator, chunks: Iterable[np.ndarray], rows: int,
                  n_sites: int, groups: list[tuple[int, int, int]],
                  adm: tuple[int, np.ndarray] | None,
                  packed: bool | None) -> tuple[FounderHaplotypes, np.ndarray]:
    """Draw every allele independently from its row's frequency, straight into the store.

    ``chunks`` yields ``(L, c)`` leaf frequencies of consecutive sites; ``groups`` and ``adm``
    as in `_draw_block`. Gives exactly the alleles of `_draw_block` over consecutive blocks of
    ``_block_width(rows)`` sites, collected by `_assemble` (the same uniform decides each
    allele, and ``rng`` ends in the same state), but scheduled in tiles (see the module
    docstring). Tiles span several stream blocks only for bit generators that can jump ahead
    (`_can_jump`: each block's stream is then read through a copy of the generator advanced to
    the block's start); others draw one block at a time. Returns the haplotypes and the pooled
    realized frequency of allele 1.
    """
    from . import kernels

    packed, buf = _new_store(rows, n_sites, packed)
    counts = np.zeros(n_sites, dtype=np.int64)
    w = _block_width(rows)
    row_thr = np.zeros(rows, dtype=np.int64)
    for r0, r1, leaf in groups:
        row_thr[r0:r1] = leaf
    n_leaf = rows if adm is None else adm[0]
    if adm is not None:
        row_thr[n_leaf:] = np.arange(rows - n_leaf)
    bg = rng.bit_generator
    per_tile = max(1, _TILE_SITES // w) if _can_jump(bg) else 1
    spare = [type(bg)() for _ in range(per_tile - 1)]

    def tiles(blocks, streams, r_start, r_stop, p):
        # slabs of rows over the blocks' sites; an even slab height keeps every slab on whole
        # 64-bit draws (rows * width is even, as the row count is)
        widths = np.array([q.shape[1] for _, q in blocks], dtype=np.int64)
        slab = max(2, (_SLAB_DRAWS // int(widths.sum())) & ~1)
        thr = np.ascontiguousarray(_thresholds(p))
        full = np.ascontiguousarray(p >= 1.0, dtype=np.uint8)
        ubuf = np.empty(min(slab, r_stop - r_start) * int(widths.sum()), dtype=np.uint32)
        for s0 in range(r_start, r_stop, slab):
            s1 = min(s0 + slab, r_stop)
            sizes = (s1 - s0) * widths
            off = np.concatenate([[0], np.cumsum(sizes)])
            u = ubuf[:int(off[-1])]                    # reused: a fresh 1 MB array per slab
            for g, o, n in zip(streams, off, sizes):   # would fault in new pages every time
                u[o:o + n] = g.random_raw(int(n) // 2).view(np.uint32)
            kernels.draw_bits(u, off[:-1], widths, s0, s1, blocks[0][0], row_thr, thr, full,
                              buf, counts, packed)

    group: list[tuple[int, np.ndarray]] = []
    done = 0

    def run_tile(blocks, streams):
        if n_leaf:
            tiles(blocks, streams, 0, n_leaf, np.concatenate([p for _, p in blocks], axis=1))
        if adm is not None:
            for blk, g in zip(blocks, streams):
                tiles([blk], [g], n_leaf, rows, np.clip(adm[1] @ blk[1], 0.0, 1.0))

    def flush():
        # stream block i starts where block i - 1 ends, rows * w_i / 2 64-bit draws later
        streams = [bg]
        for i in range(1, len(group)):
            g = spare[i - 1]
            g.state = streams[i - 1].state
            g.advance(rows * group[i - 1][1].shape[1] // 2)
            streams.append(g)
        run_tile(group, streams)
        if len(streams) > 1:
            bg.state = streams[-1].state

    workers = _draw_threads() if _can_jump(bg) else 1
    pool = None
    pending: deque = deque()
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=workers)
        cur = type(bg)()

        def flush():                              # noqa: F811
            # Tiles write disjoint sites, so they run in threads, each on generators placed at
            # its blocks' starts (`advance` skips exactly what the draws consume); ``bg`` moves
            # on past the tile, to the state the serial draw leaves it in.
            starts = []
            cur.state = bg.state
            for _, p in group:
                starts.append(cur.state)
                cur.advance(rows * p.shape[1] // 2)
            bg.state = cur.state
            gens = []
            for st in starts:
                g = type(bg)()
                g.state = st
                gens.append(g)
            while len(pending) >= 2 * workers:
                pending.popleft().result()
            pending.append(pool.submit(run_tile, list(group), gens))

    try:
        for a, p in _freq_blocks(chunks, w):
            if a != done or a % 8:
                raise RuntimeError("internal error: allele blocks out of order or misaligned")
            done = a + p.shape[1]
            group.append((a, p))
            if len(group) == per_tile:
                flush()
                group = []
        if group:
            flush()
        while pending:
            pending.popleft().result()
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if done != n_sites:
        raise RuntimeError("internal error: allele blocks do not cover every site")
    return _finish_store(buf, n_sites, packed), counts / rows


def _assemble(rows: int, n_sites: int, packed: bool | None,
              blocks: Iterable[tuple[int, np.ndarray]]) -> tuple[FounderHaplotypes, np.ndarray]:
    """Write consecutive ``(first site, (rows, w) uint8)`` blocks into the final storage.

    Every block but the last must start at a multiple of 8 sites. Returns the haplotypes and
    the pooled realized frequency of allele 1.
    """
    from . import kernels

    packed, buf = _new_store(rows, n_sites, packed)
    counts = np.zeros(n_sites, dtype=np.int64)
    done = 0
    for a, blk in blocks:
        b = a + blk.shape[1]
        if a != done or (packed and a % 8):
            raise RuntimeError("internal error: allele blocks out of order or misaligned")
        kernels.pack_bits(np.ascontiguousarray(blk, dtype=np.uint8), a, buf, counts, packed)
        done = b
    if done != n_sites:
        raise RuntimeError("internal error: allele blocks do not cover every site")
    return _finish_store(buf, n_sites, packed), counts / rows
