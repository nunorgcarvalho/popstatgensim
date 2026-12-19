"""Founder haplotypes read from tree sequences (the long time scale's founder store).

`TreeSequenceHaplotypes` is the `FounderHaplotypes` of founders that are the samples of one tree
sequence per chromosome (`founders.Coalescent`, `founders.TreeSequence`; design note
``deep_time_design.md`` section 5.2). Nothing dense over all sites is built: tskit decodes a site
for every sample at once, so the read unit is a **tile** of consecutive sites decoded for all
founders and kept bit-packed, ``(K, tile_width / 8)`` bytes, in a cache bounded in bytes (least
recently used tile evicted first). A read of some rows at some sites (`block`, `take`) decodes the
tiles it touches that are not cached and unpacks the rows it needs. When the whole packed matrix
fits the bound, a run that reads every site keeps it all after one pass, as the bulk keep of the
on-demand founders does (`founders.lazy`).

The tree sequences themselves are held by `ChromosomeSource` objects that load a chromosome's
tree sequence when a tile on it is decoded and may drop it again (a bound in bytes over the
loaded ones), so the founders of a whole genome need memory for one or a few chromosomes'
genealogies at a time, plus the tile cache.

**Tile store** (opt-in; `TreeSequenceHaplotypes.use_tile_store`, a population's
``founder_tiles`` storage option): every tile decoded once, by one or several processes, into a
file keyed by the chromosomes' recipe digests, the site ids, the samples and the tile width;
reads then come from the file (memory-mapped), in this run and in later runs that use the same
realization and site selection. The file holds the decoded tiles byte for byte, so the alleles
are the same. Decoding is tskit's and holds the GIL, so the parallel decode uses processes.

Allele 1 is the derived allele of a binary mutation model: a site's genotype is the index of the
sample's state in ``("0", "1")`` (`tskit.Variant` with those alleles; isolated samples read as
the ancestral state). The realized frequency of allele 1 at every selected site is counted once,
from the genealogy (`site_counts`), when the store is built; it is the founders' ``p0`` (D-0144).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..genome.founders import FounderHaplotypes, _as_index

__all__ = ["TreeSequenceHaplotypes", "ChromosomeSource", "site_counts", "tile_width",
           "tile_store_dir", "apply_tile_option"]

#: Default bound on the cache of decoded tiles (packed bits).
CACHE_BYTES = 2**30
#: Default bound on the tree sequences held in memory at a time (their tables' bytes). One
#: chromosome is always kept, whatever its size.
TS_BYTES = 2**32
#: Target bytes of one packed tile (sets the tile width for a number of haplotypes).
_TILE_BYTES = 2**25
#: Bounds of the tile width (sites; multiples of 8).
_MIN_TILE, _MAX_TILE = 64, 4096
#: Format of the tile store's files (part of their key).
TILE_FORMAT = 1
#: Environment variable naming the tile store's directory ("off" or empty: none).
_ENV_TILES = "POPSTATGENSIM_TILE_CACHE"
#: A lock on a tile file not touched for this long (s) is taken to be left by a dead job.
_STALE_LOCK = 1800.0


def tile_store_dir() -> Path | None:
    """Directory of the tile store: ``$POPSTATGENSIM_TILE_CACHE`` (an empty value or ``"off"``:
    none), else ``tiles/`` in the tree-sequence cache (`coalescent.cache_dir`), else None."""
    v = os.environ.get(_ENV_TILES)
    if v is not None:
        return None if v.strip() in ("", "off") else Path(v)
    from .coalescent import cache_dir

    c = cache_dir()
    return None if c is None else c / "tiles"


#: Founders read from tree sequences use the tile store by default from this many founders on
#: (``founder_tiles`` unset): decoding tile by tile in one process, as a population's first trait
#: evaluation does, took over 70 minutes at 642,000 founders on two chromosomes, against about 6
#: minutes with the store on 8 processes (``validation/deep_time/stage2.md``). The alleles are the
#: same either way.
TILE_STORE_MIN_FOUNDERS = 100_000


def apply_tile_option(founders, option) -> None:
    """Apply a population's ``founder_tiles`` storage option to ``founders`` (a `Founders`):
    False nothing; True the default directory and every available core; a path the directory;
    a dict ``{"dir": ..., "processes": ...}``; None (unset) True when there are at least
    `TILE_STORE_MIN_FOUNDERS` founders and a default directory (`tile_store_dir`), else
    nothing. Founders not read from tree sequences are left as they are."""
    if option is False:
        return
    h = getattr(founders, "haplotypes", None)
    if not isinstance(h, TreeSequenceHaplotypes):
        return
    if option is None:
        if h._n_haps // 2 < TILE_STORE_MIN_FOUNDERS or tile_store_dir() is None:
            return
        option = True
    if option is True:
        opt = {}
    elif isinstance(option, (str, os.PathLike)):
        opt = {"dir": option}
    elif isinstance(option, dict):
        opt = dict(option)
        bad = set(opt) - {"dir", "processes"}
        if bad:
            raise ValueError(f"founder_tiles: unknown keys {sorted(bad)}")
    else:
        raise ValueError(f"founder_tiles must be True, a directory or a dict, got {option!r}")
    h.use_tile_store(opt.get("dir"), processes=opt.get("processes"))


def _cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                                 # pragma: no cover
        return os.cpu_count() or 1


def _file_of(load) -> Path | None:
    """The file a chromosome's loader reads, if it reads one (a worker process can load it)."""
    f = getattr(load, "file", None)
    if f is None and hasattr(load, "load"):              # coalescent._FirstThen
        f = getattr(load.load, "file", None)
    return None if f is None else Path(f)


def _worker_main(job_path: str) -> None:
    """Worker process (``python -m popstatgensim.founders._tile_worker <job>``): decode the job's
    tiles into the tile file being written. A fresh interpreter, not a fork: tskit, tszip and
    numba's thread pool are not safe to use in a forked child."""
    import pickle
    from functools import partial

    from .coalescent import _load_ts

    with open(job_path, "rb") as fh:
        job = pickle.load(fh)
    chroms = [ChromosomeSource(name, ids, partial(_load_ts, f)) for name, f, ids in job["chroms"]]
    h = TreeSequenceHaplotypes(chroms, job["samples"],
                               np.zeros(sum(c.site_ids.shape[0] for c in chroms), np.int64),
                               cache_bytes=0, ts_bytes=0, tile=job["tile"])
    mm = np.load(job["path"], mmap_mode="r+")
    for t in job["tiles"]:
        a = t * h._tile
        bits = h._decode(a, min(h._n_sites, a + h._tile))
        mm[t, :, :bits.shape[1]] = bits
    mm.flush()


def tile_width(n_haplotypes: int) -> int:
    """Sites per tile for ``n_haplotypes`` founders: a power of two in [64, 4096] whose packed
    tile is at most about 32 MiB (4,096 sites up to 65,536 haplotypes, 64 from 4 million)."""
    w = _MAX_TILE
    while w > _MIN_TILE and int(n_haplotypes) * (w // 8) > _TILE_BYTES:
        w //= 2
    return w


def check_binary_states(ts) -> None:
    """Refuse a tree sequence whose sites do not all have ancestral state ``"0"``: the counts
    (`site_counts`) are of derived alleles and the decoded allele is state ``"1"``, which agree
    only then (msprime's binary model; audit batch 5, #18)."""
    t = ts.tables.sites
    off = np.asarray(t.ancestral_state_offset)
    st = np.asarray(t.ancestral_state)
    if ts.num_sites and not (np.all(np.diff(off) == 1) and np.all(st == ord("0"))):
        raise ValueError("the tree sequence has sites whose ancestral state is not '0'; founders "
                         "read binary sites with ancestral state '0' and derived state '1' "
                         "(msprime's BinaryMutationModel)")


def site_counts(ts, samples: np.ndarray) -> np.ndarray:
    """Number of ``samples`` (node ids) carrying a derived allele at every site of ``ts``: (S,)
    int64, counted from the genealogy without decoding genotypes. With a binary mutation model
    the derived allele is ``"1"`` (a mutation back to ``"0"`` restores the ancestral state)."""
    if ts.num_sites == 0:
        return np.zeros(0, dtype=np.int64)
    check_binary_states(ts)
    samples = np.asarray(samples, dtype=np.int32)
    # tskit's sample_count_stat builds this weight matrix with a Python membership test per
    # sample (quadratic in the samples: 13 s of chr22's 15 s at 200,000 haplotypes, 88 s at
    # 600,000); the same weights and checks, built vectorized, then the same general_stat call
    all_samples = ts.samples()
    if samples.shape[0] == 0:
        raise ValueError("Elements of sample_sets cannot be empty.")
    if np.array_equal(samples, all_samples):
        W = np.ones((all_samples.shape[0], 1), dtype=np.float64)
    else:
        if np.unique(samples).shape[0] != samples.shape[0]:
            raise ValueError("Elements of sample_sets must be lists without repeated elements.")
        member = np.isin(all_samples, samples)
        if int(member.sum()) != samples.shape[0]:
            raise ValueError("Not all elements of sample_sets are samples.")
        W = member.astype(np.float64)[:, None]
    c = ts.general_stat(W, lambda x: x, 1, windows="sites", mode="site", polarised=True,
                        span_normalise=False, strict=False)
    return np.rint(c[:, 0]).astype(np.int64)


@dataclass
class ChromosomeSource:
    """One chromosome's tree sequence and the sites of it the founders use.

    Attributes
    ----------
    name : str
        The chromosome's name (e.g. ``"22"``).
    site_ids : (m,) int64
        Ids of the tree sequence's sites that are the founders' sites on this chromosome,
        increasing.
    load : callable () -> tskit.TreeSequence
        Returns the tree sequence (from a file, a cache or memory).
    ts : tskit.TreeSequence or None
        The tree sequence when loaded.
    """

    name: str
    site_ids: np.ndarray
    load: Callable[[], object]
    ts: object | None = field(default=None, repr=False)

    def get(self):
        if self.ts is None:
            self.ts = self.load()
        return self.ts

    @property
    def loaded_bytes(self) -> int:
        return 0 if self.ts is None else int(self.ts.nbytes)


class TreeSequenceHaplotypes(FounderHaplotypes):
    """`FounderHaplotypes` decoded from tree sequences on demand (see the module docstring).

    Parameters
    ----------
    chromosomes : list of ChromosomeSource
        In the map's chromosome order; the founders' sites are their ``site_ids`` in turn.
    samples : (K,) int array
        Tree-sequence node ids of the founder haplotypes: row ``r`` is node ``samples[r]`` on
        every chromosome (rows ``2 i`` and ``2 i + 1`` are founder ``i``).
    counts : (M,) int64
        Allele-1 counts over the ``K`` rows at every site (`site_counts`), for `allele_freq`.
    cache_bytes : int
        Bound on the tile cache (packed bits); 0 keeps no tile.
    ts_bytes : int
        Bound on the tree sequences kept loaded (least recently used dropped first; the one in
        use is always kept). Sources whose ``load`` cannot reload must be kept: pass a large
        bound for those.
    tile : int, optional
        Sites per tile (a multiple of 8); default `tile_width` of the number of haplotypes.
    """

    def __init__(self, chromosomes: list[ChromosomeSource], samples, counts,
                 cache_bytes: int = CACHE_BYTES, ts_bytes: int = TS_BYTES,
                 tile: int | None = None) -> None:
        self._chroms = list(chromosomes)
        self._samples = np.ascontiguousarray(samples, dtype=np.int32)
        sizes = np.array([c.site_ids.shape[0] for c in self._chroms], dtype=np.int64)
        self._offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self._n_haps = int(self._samples.shape[0])
        self._n_sites = int(self._offsets[-1])
        if self._n_haps < 2 or self._n_haps % 2:
            raise ValueError("need an even number (>= 2) of founder haplotypes")
        if self._n_sites < 1:
            raise ValueError("the founders have no sites")
        self._counts = np.ascontiguousarray(counts, dtype=np.int64)
        if self._counts.shape != (self._n_sites,):
            raise ValueError(f"counts must have shape ({self._n_sites},)")
        self._bits = None
        self._alleles = None
        self.cache_bytes = int(cache_bytes)
        self.ts_bytes = int(ts_bytes)
        self._tile = tile_width(self._n_haps) if tile is None else int(tile)
        if self._tile < 8 or self._tile % 8:
            raise ValueError(f"tile must be a positive multiple of 8, got {self._tile}")
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cached = 0
        self._loaded: OrderedDict[int, None] = OrderedDict(
            (k, None) for k, c in enumerate(self._chroms) if c.ts is not None)
        self._variants: dict[int, object] = {}
        #: Tiles decoded so far (a tile decoded twice counts twice).
        self.tiles_decoded = 0
        #: Sites per window that mosaic decoders read at a time (`genome.store`): one tile.
        self.decode_width = self._tile
        self._store = None
        self._store_path: Path | None = None

    # -- shape ------------------------------------------------------------------------------

    @property
    def packed(self) -> bool:
        return True

    @property
    def lazy(self) -> bool:
        """Always True: alleles are decoded on demand."""
        return True

    @property
    def tile_width(self) -> int:
        """Sites per tile (the decode and cache unit)."""
        return self._tile

    @property
    def n_tiles(self) -> int:
        return (self._n_sites + self._tile - 1) // self._tile

    @property
    def chromosomes(self) -> list[ChromosomeSource]:
        return list(self._chroms)

    @property
    def samples(self) -> np.ndarray:
        """Node id of every founder haplotype row."""
        return self._samples

    @property
    def nbytes(self) -> int:
        """Bytes held: the tile cache, the counts and the loaded tree sequences."""
        return int(self._cached + self._counts.nbytes + self._samples.nbytes
                   + sum(c.loaded_bytes for c in self._chroms))

    @property
    def cached_bytes(self) -> int:
        return int(self._cached)

    @property
    def bulk(self) -> bool:
        """Whether every tile is in the cache (or in a tile store)."""
        return self._store is not None or len(self._cache) == self.n_tiles

    @property
    def tile_store(self) -> Path | None:
        """The tile store's file in use (`use_tile_store`), or None."""
        return self._store_path

    def clear_cache(self) -> None:
        """Drop every cached tile (the tree sequences stay loaded)."""
        self._cache.clear()
        self._cached = 0

    def site_location(self, sites=None) -> tuple[np.ndarray, np.ndarray]:
        """(chromosome index, tree-sequence site id) of the founders' ``sites`` (default all)."""
        idx = (np.arange(self._n_sites, dtype=np.int64) if sites is None
               else _as_index(sites, self._n_sites, "sites"))
        c = np.searchsorted(self._offsets, idx, side="right") - 1
        sid = np.empty(idx.shape[0], dtype=np.int64)
        for k in np.unique(c):
            sel = c == k
            sid[sel] = self._chroms[k].site_ids[idx[sel] - self._offsets[k]]
        return c, sid

    # -- decoding ---------------------------------------------------------------------------

    def _ts(self, k: int):
        """Chromosome ``k``'s tree sequence, loaded (others dropped beyond ``ts_bytes``)."""
        src = self._chroms[k]
        ts = src.get()
        self._loaded[k] = None
        self._loaded.move_to_end(k)
        while len(self._loaded) > 1:
            total = sum(self._chroms[j].loaded_bytes for j in self._loaded)
            if total <= self.ts_bytes:
                break
            j = next(iter(self._loaded))
            del self._loaded[j]
            self._chroms[j].ts = None
            self._variants.pop(j, None)
        return ts

    def _variant(self, k: int):
        import tskit

        ts = self._ts(k)
        v = self._variants.get(k)
        if v is None:
            v = self._variants[k] = tskit.Variant(ts, samples=self._samples, alleles=("0", "1"),
                                                  isolated_as_missing=False)
        return v

    def _decode(self, a: int, b: int) -> np.ndarray:
        """Packed alleles of every row at sites ``a:b`` (``a`` a multiple of 8): (K, ceil(w/8)).

        Each site is decoded for every haplotype and packed into one row of a site-major
        bit matrix (`kernels.pack_site`), which is then bit-transposed to haplotype rows
        (`kernels.transpose_tile`): the bits of ``np.packbits``, without an unpacked
        temporary."""
        from . import kernels as K

        k_rows = self._n_haps
        w = b - a
        P = np.zeros(((w + 7) // 8 * 8, (k_rows + 7) // 8), dtype=np.uint8)
        c = np.searchsorted(self._offsets, np.arange(a, b), side="right") - 1
        j = 0
        while j < w:                     # one run of sites per chromosome the tile spans
            k = int(c[j])
            e = j + int(np.searchsorted(c[j:], k, side="right"))
            v = self._variant(k)
            ids = self._chroms[k].site_ids[a + j - self._offsets[k]:a + e - self._offsets[k]]
            for i, sid in enumerate(ids.tolist()):
                v.decode(sid)
                K.pack_site(v.genotypes, P[j + i])
            j = e
        out = np.empty((k_rows, P.shape[0] // 8), dtype=np.uint8)
        K.transpose_tile(P, k_rows, out)
        self.tiles_decoded += 1
        return out

    def _tile_bits(self, t: int) -> np.ndarray:
        """Packed tile ``t`` (K, tile_width / 8), from the cache or decoded."""
        if self._store is not None:
            bits = self._store[t]
            nb = (min(self._n_sites, (t + 1) * self._tile) - t * self._tile + 7) >> 3
            return bits if nb == bits.shape[1] else bits[:, :nb]
        bits = self._cache.get(t)
        if bits is not None:
            self._cache.move_to_end(t)
            return bits
        a = t * self._tile
        bits = self._decode(a, min(self._n_sites, a + self._tile))
        if bits.nbytes <= self.cache_bytes:
            self._cache[t] = bits
            self._cached += bits.nbytes
            while self._cached > self.cache_bytes and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cached -= old.nbytes
        return bits

    # -- tile store ---------------------------------------------------------------------------

    def tile_key(self) -> str:
        """Key of this store's tiles: the chromosomes' recipe digests (or file SHA-256), the
        site ids, the samples and the tile width. Raises ValueError for founders without
        recorded digests."""
        prov = getattr(self, "provenance", None) or {}
        ids = prov.get("digests") or prov.get("sha256") or {}
        chroms = []
        for c in self._chroms:
            d = ids.get(c.name)
            if not d:
                raise ValueError(f"the tile store needs the recipe digest of chromosome "
                                 f"{c.name}; these founders record none")
            chroms.append([c.name, d, hashlib.sha256(
                np.ascontiguousarray(c.site_ids, dtype=np.int64).tobytes()).hexdigest()])
        content = {"format": TILE_FORMAT, "chromosomes": chroms,
                   "samples": hashlib.sha256(self._samples.tobytes()).hexdigest(),
                   "n_haplotypes": self._n_haps, "tile": self._tile}
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()

    def use_tile_store(self, directory=None, processes: int | None = None,
                       wait: float = 6 * 3600.0) -> Path:
        """Read every tile from a file of decoded tiles (see the module docstring), decoding
        them into it first if no run has (``processes`` worker processes; default every
        available core). ``directory`` defaults to `tile_store_dir`. Concurrent runs that need
        the same file: one decodes, the others wait for it (up to ``wait`` seconds). Returns
        the file's path. Alleles are unchanged."""
        d = Path(directory) if directory is not None else tile_store_dir()
        if d is None:
            raise ValueError("no tile store directory: pass one, or set "
                             f"${_ENV_TILES} or the tree-sequence cache")
        d.mkdir(parents=True, exist_ok=True)
        key = self.tile_key()
        path = d / f"{key}.npy"
        lock = d / f"{key}.lock"
        shape = (self.n_tiles, self._n_haps, self._tile // 8)
        t0 = time.monotonic()
        while not path.is_file():
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    age = time.time() - lock.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > _STALE_LOCK:
                    lock.unlink(missing_ok=True)
                    continue
                if time.monotonic() - t0 > wait:
                    raise TimeoutError(f"waited {wait:.0f} s for the tile file {path}") from None
                time.sleep(2.0)
                continue
            os.write(fd, f"{os.uname().nodename} {os.getpid()}\n".encode())
            os.close(fd)
            try:
                self._write_tiles(path, shape, lock, processes)
                with open(d / f"{key}.json", "w", encoding="utf-8") as fh:
                    json.dump({"format": TILE_FORMAT, "shape": list(shape),
                               "provenance": _plain(getattr(self, "provenance", None))},
                              fh, indent=1)
            finally:
                lock.unlink(missing_ok=True)
        mm = np.load(path, mmap_mode="r")
        if mm.shape != shape or mm.dtype != np.uint8:
            raise ValueError(f"tile file {path} has shape {mm.shape}, expected {shape}")
        self._store, self._store_path = mm, path
        self.clear_cache()
        return path

    def _write_tiles(self, path: Path, shape: tuple, lock: Path, processes: int | None) -> None:
        """Decode every tile into ``path`` (through a temporary file renamed at the end)."""
        tmp = path.with_name(f".{path.name}.tmp-{os.uname().nodename}-{os.getpid()}")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
        del mm
        try:
            P = _cores() if processes is None else max(1, int(processes))
            T = self.n_tiles
            P = min(P, T)
            if P == 1:
                mm = np.load(tmp, mmap_mode="r+")
                for t in range(T):
                    a = t * self._tile
                    bits = self._decode(a, min(self._n_sites, a + self._tile))
                    mm[t, :, :bits.shape[1]] = bits
                    if t % 16 == 0:
                        os.utime(lock)
                mm.flush()
                del mm
            else:
                self.tiles_decoded += self._write_tiles_workers(tmp, lock, T, P)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _write_tiles_workers(self, tmp: Path, lock: Path, T: int, P: int) -> int:
        """Decode the tiles into ``tmp`` in ``P`` worker processes (each a fresh interpreter
        running `_worker_main`); contiguous runs of tiles, so a worker loads few chromosomes."""
        import pickle
        import subprocess
        import sys

        files = [_file_of(c.load) for c in self._chroms]
        if any(f is None for f in files):
            raise ValueError("parallel decoding needs every chromosome's tree sequence in a "
                             "file (the tree-sequence cache is off); use processes=1")
        procs, jobs, logs = [], [], []
        # the workers import this same popstatgensim, on one thread each
        src = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join([src] + [p for p in os.environ.get(
                       "PYTHONPATH", "").split(os.pathsep) if p]))
        try:
            for w in range(P):
                tiles = list(range((w * T) // P, ((w + 1) * T) // P))
                job = tmp.with_name(f"{tmp.name}.job{w}")
                with open(job, "wb") as fh:
                    pickle.dump({"chroms": [(c.name, str(f), np.asarray(c.site_ids))
                                            for c, f in zip(self._chroms, files)],
                                 "samples": self._samples, "tile": self._tile,
                                 "path": str(tmp), "tiles": tiles}, fh)
                jobs.append(job)
                log = open(tmp.with_name(f"{tmp.name}.log{w}"), "w+b")
                logs.append(log)
                procs.append(subprocess.Popen(
                    [sys.executable, "-m", "popstatgensim.founders._tile_worker", str(job)],
                    stdout=log, stderr=subprocess.STDOUT, env=env))
            while any(p.poll() is None for p in procs):
                os.utime(lock)
                if any(p.returncode not in (None, 0) for p in procs):
                    break
                time.sleep(1.0)
            bad = [w for w, p in enumerate(procs) if p.returncode not in (None, 0)]
            if bad:
                logs[bad[0]].seek(0)
                msg = logs[bad[0]].read().decode(errors="replace")[-2000:]
                raise RuntimeError(f"tile worker {bad[0]} failed:\n{msg}")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            for f in logs:
                f.close()
                Path(f.name).unlink(missing_ok=True)
            for j in jobs:
                j.unlink(missing_ok=True)
        return T

    # -- reads ------------------------------------------------------------------------------

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        """Alleles at sites ``start:stop`` as (K, stop-start) uint8 (rows ``rows`` if given)."""
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        k = self._n_haps if rows is None else rows.shape[0]
        out = np.empty((k, stop - start), dtype=np.uint8)
        if stop == start or k == 0:
            return out
        W = self._tile
        for t in range(start // W, (stop - 1) // W + 1):
            a = max(start, t * W)
            b = min(stop, (t + 1) * W)
            bits = self._tile_bits(t)
            lo = a - t * W
            b0, b1 = lo >> 3, (b - t * W + 7) >> 3
            src = bits[:, b0:b1] if rows is None else bits[rows, b0:b1]
            u = np.unpackbits(src, axis=1, count=b - t * W - 8 * b0)
            out[:, a - start:b - start] = u[:, lo - 8 * b0:]
        return out

    def _take_sites_direct(self, sites: np.ndarray, rows: np.ndarray | None) -> np.ndarray:
        """Decode ``sites`` directly via ``tskit.Variant.decode`` without building full tiles."""
        k = self._n_haps if rows is None else rows.shape[0]
        u_s, inv = np.unique(sites, return_inverse=True)
        m = u_s.shape[0]
        if m == 0 or k == 0:
            return np.empty((k, sites.shape[0]), dtype=np.uint8)
        # Write row-major per site (contiguous K-byte slices), then transpose.
        buf = np.empty((m, k), dtype=np.uint8)
        c = np.searchsorted(self._offsets, u_s, side="right") - 1
        j = 0
        while j < m:
            ch = int(c[j])
            e = j + int(np.searchsorted(c[j:], ch, side="right"))
            v = self._variant(ch)
            ids = self._chroms[ch].site_ids[u_s[j:e] - self._offsets[ch]]
            for i, sid in enumerate(ids.tolist()):
                v.decode(sid)
                g = v.genotypes if rows is None else v.genotypes[rows]
                buf[j + i] = np.asarray(g, dtype=np.uint8) & np.uint8(1)
            j = e
        if m == sites.shape[0] and np.array_equal(inv, np.arange(m)):
            return buf.T
        return buf[inv].T

    def take(self, sites, rows=None) -> np.ndarray:
        """Alleles at the given sites as (K, len(sites)) uint8 (rows ``rows`` if given)."""
        sites = _as_index(sites, self._n_sites, "sites")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        k = self._n_haps if rows is None else rows.shape[0]
        out = np.empty((k, sites.shape[0]), dtype=np.uint8)
        if sites.shape[0] == 0 or k == 0:
            return out
        W = self._tile
        tiles = sites // W
        sparse_sel = []
        for t in np.unique(tiles).tolist():
            sel = np.flatnonzero(tiles == t)
            if self._store is None and t not in self._cache:
                tile_len = min(self._n_sites, (t + 1) * W) - t * W
                if sel.size * 4 < tile_len or int(np.unique(sites[sel]).shape[0]) * 4 < tile_len:
                    sparse_sel.append(sel)
                    continue
            bits = self._tile_bits(int(t))
            j = sites[sel] - t * W
            src = bits[:, j >> 3] if rows is None else bits[np.ix_(rows, j >> 3)]
            out[:, sel] = (src >> (7 - (j & 7)).astype(np.uint8)) & np.uint8(1)
        if sparse_sel:
            all_sel = np.concatenate(sparse_sel) if len(sparse_sel) > 1 else sparse_sel[0]
            out[:, all_sel] = self._take_sites_direct(sites[all_sel], rows)
        return out

    def allele_freq(self, sites=None) -> np.ndarray:
        """Realized frequency of allele 1 over the ``K`` founder haplotypes (from the counts
        taken when the store was built; nothing is decoded)."""
        if sites is None:
            return self._counts / self._n_haps
        sites = _as_index(sites, self._n_sites, "sites")
        return self._counts[sites] / self._n_haps

    def materialize(self, packed: bool | None = None) -> FounderHaplotypes:
        """The same alleles in an eager `FounderHaplotypes` (decodes every tile)."""
        k, m = self._n_haps, self._n_sites
        if packed is False:
            return FounderHaplotypes(self.block(0, m), packed=False)
        bits = np.empty((k, (m + 7) // 8), dtype=np.uint8)
        W = self._tile
        for t in range(self.n_tiles):
            tb = self._tile_bits(t)
            bits[:, t * W // 8:t * W // 8 + tb.shape[1]] = tb
        return FounderHaplotypes.from_packed(bits, m, copy=False)

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_store"] = None                  # reopened from its path
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        if self._store_path is not None and Path(self._store_path).is_file():
            self._store = np.load(self._store_path, mmap_mode="r")
        else:
            self._store_path = None

    def __repr__(self) -> str:
        return (f"TreeSequenceHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, "
                f"chromosomes={len(self._chroms)}, tile={self._tile}, "
                f"cached={self._cached} B)")


def _plain(obj):
    """``obj`` with numpy scalars and arrays made JSON-friendly (for the tile file's note)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
