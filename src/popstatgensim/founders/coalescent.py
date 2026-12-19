"""Founders from the long time scale: a coalescent history (msprime) or any tree sequence.

Design note ``docs/architecture/deep_time_design.md`` (sections 5 and 8, stage 1) and its review
(thesisMgr ``notes/deep_time_design_review.md``); user rulings D-0141 to D-0151.

- `Coalescent`: a neutral coalescent history simulated with msprime, one tree sequence per
  chromosome, with stdpopsim's demographic models and genetic maps (or a demes graph, or one
  constant-size deme), a binary mutation model (allele 1 is the derived allele), and the
  discrete-time Wright-Fisher model for the recent generations. Its founders are the samples of
  the history at the hand-off (the start of the short time scale).
- `TreeSequence`: founders that are the samples of tree sequences made elsewhere (for example by
  SLiM, D-0149), one file per chromosome.

**The founder spec supplies the map** (section 5.1). Sites come out of the history, so these
specs make the `GenomeMap` themselves (`FounderSpec.make`): the genome slot is a site selection
(`study.genome.Sites`: ``"sequence"``, ``"maf>=x"``, ``"array"``, explicit positions;
`founders.sites`), and genetic positions are read off the same genetic map the history used, so
the two time scales share one map.

**p0** (D-0144, D-0148): the allele frequency realized in the founders, who are the whole
population at the hand-off. `Founders.freq` is that frequency, counted from the genealogy.

**Size at the hand-off** (D-0142): `Coalescent.handoff_size` sets the sampled demes' size just
above the hand-off (constant, no growth, from the hand-off back to the deme's next event); it
should be the short time scale's effective size. Unset, it is the number of founders sampled
from the deme (the census size of a population the founders are the whole of).

**Time** (D-0152). Without ``runin`` the history's time 0 is the hand-off. With ``runin = R``
the history is read in time before today and shifted by ``R`` (`histories.shift_graph`): the
hand-off sits ``R`` generations before today, so the history stays fixed in time before today
whatever the run-in's length. The package's named histories (``model="uk_fitted@1"``,
`founders.histories`) are written in time before today and need ``runin``.

**DTWF window** (D-0152): ``recent_model=("dtwf", "auto")`` (the default) ends the window after
the last steep size change of the sampled demes above the hand-off (`histories.dtwf_window`;
200 generations for ``uk_fitted@1`` with a 50-generation run-in).

**Realizations and replicates** (review 6.1). A realization is one simulated history, fixed by
its seed. By default each population draws its own (``library_size`` None: an independent draw
from the founders' random stream). With ``library_size = L`` the spec has a library of ``L``
realizations whose seeds depend on the spec alone (not on the population's seed), and each
population uses member ``k`` drawn from its founders' stream; ``realization = k`` pins the
member. Populations sharing a member share their founders' genomes: checks whose variance comes
from founder genotypes must say so. The member used is recorded (`provenance`). Which policy is
the default is the user's decision (M52-design); the default here is independent draws.

**Recipe and cache** (D-0098). msprime is deterministic given its version, the history and the
seed, so a realization is a recipe: the spec, the realization seed and the package versions. Its
tree sequences are cached as tszip files content-addressed by the recipe's digest
(`cache_dir`: ``$POPSTATGENSIM_TS_CACHE`` or ``~/.cache/popstatgensim/treeseq``), and a saved
population copies them next to the save. A recipe is re-simulated only with the msprime (and
stdpopsim) versions that wrote it; otherwise loading fails loudly (`FounderRecipeError`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..core.errors import require
from ..genome.founders import FounderHaplotypes, _as_index
from ..genome.map import GenomeMap
from . import histories as _hist
from .base import Founders, FounderSpec
from .sites import ArrayShortfallError, parse_rule, select_sites
from .treeseq import CACHE_BYTES, TS_BYTES, ChromosomeSource, TreeSequenceHaplotypes, site_counts

log = logging.getLogger(__name__)

__all__ = ["Coalescent", "TreeSequence", "AmplifiedCoalescent", "AmplifiedHaplotypes",
           "amplify_coalescent", "cache_dir", "TS_RECIPE_FORMAT", "DEFAULT_MUTATION_RATE"]

#: Version of the tree-sequence recipe (what the digest covers and how seeds are derived). Bump
#: it when the same spec and seed would give a different history.
TS_RECIPE_FORMAT = 1
#: Mutation rate per bp per generation when neither the spec nor its stdpopsim model sets one
#: (stdpopsim's HomSap default).
DEFAULT_MUTATION_RATE = 1.29e-8
_SEED_MAX = 2**31 - 1
_ENV_CACHE = "POPSTATGENSIM_TS_CACHE"


def cache_dir() -> Path | None:
    """Directory of cached tree sequences: ``$POPSTATGENSIM_TS_CACHE`` (an empty value or
    ``"off"`` disables the cache) or ``~/.cache/popstatgensim/treeseq``."""
    v = os.environ.get(_ENV_CACHE)
    if v is not None:
        return None if v.strip() in ("", "off") else Path(v)
    return Path.home() / ".cache" / "popstatgensim" / "treeseq"


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(obj) -> str:
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def _derive(entropy: int | str, *key: int) -> int:
    """A seed in [1, 2^31 - 1] from ``entropy`` and an integer key (numpy SeedSequence)."""
    if isinstance(entropy, str):
        entropy = int(entropy[:32], 16)
    ss = np.random.SeedSequence(int(entropy), spawn_key=tuple(int(k) for k in key))
    return int(ss.generate_state(1, dtype=np.uint64)[0] % _SEED_MAX) + 1


def _name_key(name: str) -> int:
    return int(hashlib.sha256(str(name).encode()).hexdigest()[:8], 16)


def _chrom_id(name) -> str:
    s = str(name)
    return s[3:] if s.lower().startswith("chr") else s


def _versions(stdpopsim_used: bool) -> dict:
    import msprime

    v = {"msprime": msprime.__version__}
    if stdpopsim_used:
        import stdpopsim

        v["stdpopsim"] = stdpopsim.__version__
    return v


# ---------------------------------------------------------------------------------------------
# Tree-sequence files
# ---------------------------------------------------------------------------------------------

def _load_ts(path: Path):
    import tskit

    path = Path(path)
    if path.suffix == ".tsz":
        tszip = require("tszip", "coalescent")
        return tszip.decompress(str(path))
    return tskit.load(str(path))


def _write_tsz(ts, path: Path) -> None:
    """Write ``ts`` to ``path`` (tszip), atomically."""
    tszip = require("tszip", "coalescent")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        tszip.compress(ts, str(tmp))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


_META_FORMAT = 1


def _meta_path(tsz_path: Path) -> Path:
    return tsz_path.with_suffix(".meta.npz")


def _read_meta(tsz_path: Path | None) -> dict | None:
    """Read the lightweight ``{digest}.meta.npz`` sidecar next to a ``.tsz`` file, or None."""
    if tsz_path is None or tsz_path.suffix != ".tsz":
        return None
    p = _meta_path(tsz_path)
    if not p.is_file():
        return None
    try:
        if p.stat().st_mtime_ns < tsz_path.stat().st_mtime_ns:
            return None
        with np.load(p, allow_pickle=False) as z:
            if int(z["meta_format"]) != _META_FORMAT:
                return None
            return {
                "samples": np.asarray(z["samples"], dtype=np.int32),
                "counts": np.asarray(z["counts"], dtype=np.int64),
                "positions": np.asarray(z["positions"], dtype=np.float64),
                "deme": np.asarray(z["deme"], dtype=np.int32),
                "deme_names": z["deme_names"].tolist(),
            }
    except Exception:
        return None


def _write_meta(tsz_path: Path, samples: np.ndarray, counts: np.ndarray, positions: np.ndarray,
                deme: np.ndarray, deme_names: list[str]) -> None:
    """Write ``{digest}.meta.npz`` next to ``tsz_path``, atomically (best-effort)."""
    if tsz_path.suffix != ".tsz":
        return
    path = _meta_path(tsz_path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            np.savez(
                fh,
                meta_format=np.int32(_META_FORMAT),
                samples=np.asarray(samples, dtype=np.int32),
                counts=np.asarray(counts, dtype=np.int64),
                positions=np.asarray(positions, dtype=np.float64),
                deme=np.asarray(deme, dtype=np.int32),
                deme_names=(np.asarray(deme_names, dtype=str) if deme_names
                            else np.empty(0, dtype="U1")),
            )
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


class _Loader:
    """Loads one chromosome's tree sequence from the first of ``paths`` that exists; holds the
    tree sequence itself when there is no file (cache disabled)."""

    def __init__(self, paths: list[Path], ts=None) -> None:
        self.paths = [Path(p) for p in paths]
        self.ts = ts

    def __call__(self):
        if self.ts is not None:
            return self.ts
        for p in self.paths:
            if p.is_file():
                return _load_ts(p)
        raise FileNotFoundError(f"tree sequence not found: {', '.join(map(str, self.paths))}")

    @property
    def file(self) -> Path | None:
        for p in self.paths:
            if p.is_file():
                return p
        return None


# ---------------------------------------------------------------------------------------------
# Genetic maps
# ---------------------------------------------------------------------------------------------

def _rate_map(genetic_map: str | None, species: str, chrom: str, length_bp: float | None,
              rate: float | None):
    """The chromosome's recombination map (msprime.RateMap): a stdpopsim genetic map, or a
    uniform one of ``length_bp`` at ``rate``."""
    import msprime

    if genetic_map is None:
        return msprime.RateMap.uniform(float(length_bp), float(rate))
    import warnings

    stdpopsim = require("stdpopsim", "coalescent")
    sp = stdpopsim.get_species(species)
    gm = sp.get_genetic_map(genetic_map)
    with warnings.catch_warnings():
        # a map on another assembly than stdpopsim's genome warns; positions are the map's
        warnings.simplefilter("ignore", UserWarning)
        return gm.get_chromosome_map(chrom)


def _rate_map_cm(rm, pos: np.ndarray) -> np.ndarray:
    """Genetic positions (cM from the chromosome's start) of base-pair positions ``pos``."""
    return 100.0 * np.asarray(rm.get_cumulative_mass(np.asarray(pos, dtype=np.float64)),
                              dtype=np.float64)


def _map_span(rm) -> float:
    """Length in bp of a map's known part (from its first to its last non-missing rate)."""
    rate = np.asarray(rm.rate)
    ok = np.flatnonzero(~np.isnan(rate))
    if ok.size == 0:
        return float(rm.sequence_length)
    return float(rm.right[ok[-1]] - rm.left[ok[0]])


# ---------------------------------------------------------------------------------------------
# Shared construction: tree sequences -> (map, founders)
# ---------------------------------------------------------------------------------------------

def _as_sites(genome):
    from ..study.genome import Sites

    if genome is None:
        return Sites()
    if isinstance(genome, GenomeMap):
        raise TypeError("these founders supply the genetic map: give the genome slot as a site "
                        "selection (study.genome.Sites, e.g. {'kind': 'sites', 'select': "
                        "'array'}), not a GenomeMap")
    if isinstance(genome, dict):
        from ..study.genome import GenomeSpec

        genome = GenomeSpec.from_dict(genome)
    if not isinstance(genome, Sites):
        raise TypeError(f"these founders supply the genetic map: the genome slot must be a "
                        f"site selection (kind 'sites'), got {type(genome).__name__}")
    return genome


def _build(names: list[str], loaders: list[_Loader], rate_maps: list, samples: np.ndarray,
           deme: np.ndarray, deme_names: list[str], sites, *, cache_bytes: int, ts_bytes: int,
           keep_loaded: bool, provenance: dict, first=None,
           meta_cache_dir: Path | None = None,
           strict_array: bool = False) -> tuple[GenomeMap, Founders]:
    """Count, select, and wrap: the map and founders of the chromosomes' tree sequences.
    ``first`` is the first chromosome's tree sequence when the caller has loaded it already."""
    rule = parse_rule(sites.select)
    counts, positions, lengths, wanted, held = [], [], [], [], []
    budget = 2**62 if keep_loaded else ts_bytes
    for c, (name, load) in enumerate(zip(names, loaders)):
        ts_file = load.file
        if not (c == 0 and first is not None) and not keep_loaded and not isinstance(load, _FirstThen):
            meta = _read_meta(ts_file)
            if meta is not None and np.array_equal(samples, meta["samples"]):
                counts.append(meta["counts"])
                positions.append(meta["positions"])
                lengths.append(_map_span(rate_maps[c]))
                if rule.kind == "positions":
                    wanted.append(sites.positions_on(c))
                held.append(None)
                continue
        ts = first if c == 0 and first is not None else load()
        if c == 0:
            first = None
        all_samples = ts.samples()
        all_match = np.array_equal(samples, all_samples)
        if not (all_match or np.isin(samples, all_samples).all()):
            raise ValueError(f"chromosome {name}: the founder nodes are not samples of its tree "
                             "sequence")
        cnt_c = site_counts(ts, samples)
        pos_c = np.asarray(ts.tables.sites.position, dtype=np.float64)
        if (meta_cache_dir is not None and ts_file is not None
                and ts_file.parent == meta_cache_dir and all_match):
            d_arr, d_names = _deme_of_samples(ts, all_samples)
            _write_meta(ts_file, all_samples, cnt_c, pos_c, d_arr, d_names)
        counts.append(cnt_c)
        positions.append(pos_c)
        lengths.append(_map_span(rate_maps[c]))
        if rule.kind == "positions":
            wanted.append(sites.positions_on(c))
        # keep the first chromosomes loaded while they fit (they are read first)
        if sum(t.nbytes for t in held if t is not None) + ts.nbytes <= budget or c == 0:
            held.append(ts)
        else:
            held.append(None)
        del ts
    sel = select_sites(rule, counts, samples.shape[0], positions, lengths,
                       wanted if rule.kind == "positions" else None,
                       strict_array=strict_array)
    chrom, pos_bp, pos_cm, chrom_cm, cnt, sources = [], [], [], [], [], []
    for c, ids in enumerate(sel.site_ids):
        rm = rate_maps[c]
        p = positions[c][ids]
        chrom.append(np.full(ids.shape[0], c, dtype=np.int32))
        pos_bp.append(np.rint(p).astype(np.int64))
        pos_cm.append(_rate_map_cm(rm, p))
        chrom_cm.append(100.0 * float(rm.total_mass))
        cnt.append(counts[c][ids])
        sources.append(ChromosomeSource(names[c], ids, loaders[c], held[c]))
    mp = GenomeMap(np.concatenate(chrom), np.concatenate(pos_bp), np.concatenate(pos_cm),
                   np.asarray(chrom_cm, dtype=np.float64))
    mp = sites.decorate(mp)
    haps = TreeSequenceHaplotypes(sources, samples, np.concatenate(cnt),
                                  cache_bytes=cache_bytes,
                                  ts_bytes=(2**62 if keep_loaded else ts_bytes))
    haps.provenance = {**provenance, "sites": sel.report}
    f = Founders(haps, deme, deme_names, haps.allele_freq())
    return mp, f


def _deme_of_samples(ts, samples: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Each founder's deme (the population of its first node) and the demes' names, in the order
    they first appear."""
    pops = np.asarray(ts.tables.nodes.population)[samples[0::2]]
    u, first_idx = np.unique(pops, return_index=True)
    order = u[np.argsort(first_idx)].tolist()
    names = []
    for p in order:
        md = ts.population(p).metadata if p >= 0 else None
        nm = md.get("name") if isinstance(md, dict) else None
        names.append(str(nm) if nm else f"pop{p}")
    # Map sorted unique values u -> appearance rank, then searchsorted on pops.
    inv_order = np.empty(u.shape[0], dtype=np.int32)
    inv_order[np.argsort(first_idx)] = np.arange(u.shape[0], dtype=np.int32)
    deme = inv_order[np.searchsorted(u, pops)] if pops.size else np.empty(0, dtype=np.int32)
    return deme, names


# ---------------------------------------------------------------------------------------------
# Coalescent
# ---------------------------------------------------------------------------------------------

class Coalescent(FounderSpec, kind="coalescent"):
    """Founders from a neutral coalescent history (msprime; see the module docstring).

    Parameters
    ----------
    samples : dict of str -> int
        Founders sampled from each deme of the history at the hand-off (time 0), in the order of
        the founders' demes. With neither ``model`` nor ``demography``, one deme (its name is
        the only key) of constant size ``handoff_size``.
    model : str, optional
        A history of the package (``"uk_fitted@1"``, `founders.histories`; needs ``runin``) or a
        stdpopsim demographic model of ``species`` (e.g. ``"AncientEurope_4A21"``).
    demography : dict, optional
        A demes graph (``demes`` dict form, time units generations), instead of ``model``.
    handoff_size : float, optional
        Size of the sampled demes just above the hand-off: they are held at it, without growth,
        from the hand-off back to their next event (D-0142: the short time scale's effective
        size). None: each deme's number of founders.
    model_edits : dict, optional
        Further edits of the history at time 0: ``{"sizes": {deme: size}, "growth_rates":
        {deme: rate}}`` (applied before ``handoff_size``).
    species : str
        stdpopsim species of ``model`` and ``genetic_map``.
    chromosomes : tuple of str
        Chromosomes simulated, each its own history (``"22"`` or ``"chr22"``; with no genetic
        map, any names).
    genetic_map : str, optional
        A stdpopsim genetic map (default ``"HapMapII_GRCh37"``, the map of `GenomeMap.human_like`
        and of the ukb_like fit; positions are on its assembly). None: uniform chromosomes of
        ``length_bp`` at ``recombination_rate``.
    length_bp, recombination_rate : float, optional
        The uniform chromosomes (only without a genetic map).
    mutation_rate : float, optional
        Per bp per generation; None: the stdpopsim model's, else `DEFAULT_MUTATION_RATE`.
    recent_model : (str, float or "auto") or None
        ``("dtwf", T)``: the discrete-time Wright-Fisher model for the ``T`` generations above
        the hand-off, then Hudson's coalescent (needed when the founders are a large share of
        the population, as they are at the hand-off). ``("dtwf", "auto")`` (the default): ``T``
        ends after the last steep size change (`histories.dtwf_window`, D-0152). None: Hudson's
        coalescent throughout.
    runin : float, optional
        The run-in's length (generations from the hand-off to today): the history (``model`` or
        ``demography``) is read in time before today and shifted by it (D-0152). None: the
        history's time 0 is the hand-off (not allowed for the package's named histories).
    library_size : int, optional
        Draw the realization from a library of this many (see the module docstring); None:
        independent draws.
    realization : int, optional
        Pin the library member (``0 <= realization < library_size`` when both are given).
    """

    samples: dict[str, int]
    model: str | None = None
    demography: dict[str, Any] | None = None
    handoff_size: float | None = None
    model_edits: dict[str, Any] | None = None
    species: str = "HomSap"
    chromosomes: tuple[str, ...] = ("22",)
    genetic_map: str | None = "HapMapII_GRCh37"
    length_bp: float | None = None
    recombination_rate: float | None = None
    mutation_rate: float | None = None
    mutation_scale: float = 1.0
    shortfall_policy: Literal["raise", "fallback"] = "raise"
    recent_model: tuple[str, float | str] | None = ("dtwf", "auto")
    dtwf_threshold: float = _hist.ADAPTIVE_DTWF_THRESHOLD
    library_size: int | None = None
    realization: int | None = None
    runin: float | None = None
    handoff_curve: bool = False

    supplies_map = True

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        if isinstance(data, dict) and "dtwf_window" in data:
            data = dict(data)
            w = data.pop("dtwf_window")
            if "recent_model" in data and data["recent_model"] is not None:
                raise ValueError("give dtwf_window or recent_model, not both")
            if w is None or (not isinstance(w, str) and float(w) == 0.0):
                data["recent_model"] = None
            else:
                data["recent_model"] = ("dtwf", w)
        return super().from_dict(data, _loc=_loc)

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        if out.get("mutation_scale") == 1.0:
            out.pop("mutation_scale", None)
        if out.get("shortfall_policy") == "raise":
            out.pop("shortfall_policy", None)
        if out.get("dtwf_threshold") == _hist.ADAPTIVE_DTWF_THRESHOLD:
            out.pop("dtwf_threshold", None)
        if not out.get("handoff_curve"):
            out.pop("handoff_curve", None)
        return out

    def validate(self):
        if not self.samples or any(int(v) < 1 for v in self.samples.values()):
            raise ValueError("samples must map each sampled deme to a positive number of founders")
        if self.model is not None and self.demography is not None:
            raise ValueError("give a stdpopsim model or a demes graph, not both")
        if self.model is None and self.demography is None and len(self.samples) != 1:
            raise ValueError("without a model or demography there is one deme: samples must have "
                             "one key")
        if self.handoff_size is not None and not self.handoff_size > 0:
            raise ValueError(f"handoff_size must be > 0, got {self.handoff_size}")
        if not self.chromosomes:
            raise ValueError("chromosomes must name at least one chromosome")
        if len(set(map(_chrom_id, self.chromosomes))) != len(self.chromosomes):
            raise ValueError("chromosomes must be distinct")
        if self.genetic_map is None:
            if self.length_bp is None or self.recombination_rate is None:
                raise ValueError("without a genetic map give length_bp and recombination_rate")
            if not self.length_bp >= 1 or not self.recombination_rate >= 0:
                raise ValueError("length_bp must be >= 1 and recombination_rate >= 0")
        elif self.length_bp is not None or self.recombination_rate is not None:
            raise ValueError("length_bp and recombination_rate are for uniform chromosomes "
                             "(genetic_map None)")
        if self.mutation_rate is not None and not self.mutation_rate > 0:
            raise ValueError("mutation_rate must be > 0")
        if not (np.isfinite(self.mutation_scale) and self.mutation_scale > 0):
            raise ValueError(f"mutation_scale must be > 0, got {self.mutation_scale}")
        if self.shortfall_policy not in ("raise", "fallback"):
            raise ValueError(f"shortfall_policy must be 'raise' or 'fallback', got "
                             f"{self.shortfall_policy!r}")
        if not (np.isfinite(self.dtwf_threshold) and 0.0 < self.dtwf_threshold < 1.0):
            raise ValueError(f"dtwf_threshold must lie in (0, 1), got {self.dtwf_threshold}")
        if self.recent_model is not None:
            kind, t = self.recent_model
            if kind != "dtwf" or not (t in ("auto", "short", "adaptive")
                                      or (not isinstance(t, str) and t > 0)):
                raise ValueError(
                    "recent_model must be ('dtwf', T) with T > 0 or one of "
                    "'auto', 'short', 'adaptive', or None"
                )
        if self.runin is not None and not self.runin >= 0:
            raise ValueError(f"runin must be >= 0, got {self.runin}")
        if self.handoff_curve:
            if self.demography is None:
                raise ValueError("handoff_curve is for a demes graph (demography) that gives the "
                                 "sizes at the hand-off itself")
            if self.handoff_size is not None:
                raise ValueError("handoff_curve: the graph gives the size at the hand-off "
                                 "(D-0169); leave handoff_size unset")
        if _hist.is_named(self.model):
            h = _hist.history(self.model)
            if self.runin is None:
                raise ValueError(f"history {self.model} is written in time before today: give "
                                 "runin (the run-in's length in generations)")
            if h.handoff == "curve" and self.handoff_size is not None:
                raise ValueError(f"history {self.model} gives the size at the hand-off itself "
                                 "(one curve for both time scales, D-0169): leave handoff_size "
                                 "unset")
            ok_runin = self.runin <= h.max_runin if h.allow_exact_handoff else self.runin < h.max_runin
            if not ok_runin:
                raise ValueError(f"history {self.model} holds the hand-off size only up to "
                                 f"{h.max_runin:g} generations before today; a run-in of "
                                 f"{self.runin:g} would cut into its fitted epoch")
        if self.library_size is not None and self.library_size < 1:
            raise ValueError("library_size must be >= 1")
        if self.realization is not None:
            if self.realization < 0:
                raise ValueError("realization must be >= 0")
            if self.library_size is not None and self.realization >= self.library_size:
                raise ValueError("realization must be < library_size")
        if self.model_edits is not None:
            bad = set(self.model_edits) - {"sizes", "growth_rates"}
            if bad:
                raise ValueError(f"unknown model_edits {sorted(bad)} (sizes, growth_rates)")

    # -- the history ----------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Number of founders."""
        return int(sum(int(v) for v in self.samples.values()))

    def _uses_stdpopsim(self) -> bool:
        return ((self.model is not None and not _hist.is_named(self.model))
                or self.genetic_map is not None)

    def demography_model(self):
        """The msprime.Demography simulated, with ``model_edits`` and ``handoff_size`` applied."""
        import msprime

        R = float(self.runin or 0.0)
        if _hist.is_named(self.model):
            require("demes", "coalescent")
            dem = msprime.Demography.from_demes(_hist.shift_graph(
                _hist.history(self.model).graph, R))
        elif self.model is not None:
            stdpopsim = require("stdpopsim", "coalescent")
            dem = stdpopsim.get_species(self.species).get_demographic_model(self.model).model
            dem = dem.copy() if hasattr(dem, "copy") else dem
            if R > 0:
                require("demes", "coalescent")
                dem = msprime.Demography.from_demes(_hist.shift_graph(dem.to_demes(), R))
        elif self.demography is not None:
            demes = require("demes", "coalescent")
            dem = msprime.Demography.from_demes(_hist.shift_graph(
                demes.Builder.fromdict(dict(self.demography)).resolve(), R))
        else:
            (name, n), = self.samples.items()
            size = float(n) if self.handoff_size is None else float(self.handoff_size)
            dem = msprime.Demography()
            dem.add_population(name=name, initial_size=size)
        names = {p.name for p in dem.populations}
        missing = sorted(set(self.samples) - names)
        if missing:
            raise ValueError(f"sampled demes {missing} are not in the history (its demes: "
                             f"{sorted(names)})")
        edits = self.model_edits or {}
        for name, s in (edits.get("sizes") or {}).items():
            dem[name].initial_size = float(s)
        for name, r in (edits.get("growth_rates") or {}).items():
            dem[name].growth_rate = float(r)
        if self.handoff_curve or (_hist.is_named(self.model)
                                  and _hist.history(self.model).handoff == "curve"):
            return dem      # the curve's own size at the hand-off (D-0169)
        preserve_growth = (
            _hist.is_named(self.model) and _hist.history(self.model).preserve_growth_at_handoff
        )
        for name, n in self.samples.items():
            if preserve_growth and dem[name].growth_rate != 0.0:
                if self.handoff_size is not None:
                    orig_size = float(dem[name].initial_size)
                    orig_rate = float(dem[name].growth_rate)
                    target_size = float(self.handoff_size)
                    if abs(target_size - orig_size) / max(orig_size, 1.0) > 1e-6:
                        # the hand-off generation takes the target size; from generation 1 the
                        # curve resumes. An epoch boundary of the history at or before 1 already
                        # resumes it there, so no event is added after it (one added at 1.0 would
                        # override that boundary's growth rate; audit batch 5, #6)
                        early = [e for e in dem.events
                                 if isinstance(e, msprime.demography.PopulationParametersChange)
                                 and e.population == name and e.time <= 1.0]
                        if early:
                            first = min(early, key=lambda e: e.time)
                            if first.initial_size is None:
                                first.initial_size = orig_size * float(np.exp(-orig_rate * first.time))
                            if first.growth_rate is None:
                                first.growth_rate = orig_rate
                        else:
                            dem.add_population_parameters_change(
                                time=1.0,
                                initial_size=orig_size * float(np.exp(-orig_rate)),
                                growth_rate=orig_rate,
                                population=name,
                            )
                        dem[name].initial_size = target_size
                        dem[name].growth_rate = 0.0
                        dem.sort_events()
            else:
                dem[name].initial_size = float(n if self.handoff_size is None else self.handoff_size)
                dem[name].growth_rate = 0.0
        return dem

    def _mutation_rate(self) -> float:
        if self.mutation_rate is not None:
            return float(self.mutation_rate)
        if _hist.is_named(self.model):
            return float(_hist.history(self.model).mutation_rate)
        if self.model is not None:
            stdpopsim = require("stdpopsim", "coalescent")
            r = stdpopsim.get_species(self.species).get_demographic_model(self.model).mutation_rate
            if r is not None:
                return float(r)
        return DEFAULT_MUTATION_RATE

    def _effective_mutation_rate(self) -> float:
        return self._mutation_rate() * float(self.mutation_scale)

    def rate_map(self, chrom: str):
        """The recombination map of chromosome ``chrom`` (msprime.RateMap)."""
        return _rate_map(self.genetic_map, self.species, _chrom_id(chrom), self.length_bp,
                         self.recombination_rate)

    def _history_content(self) -> dict:
        """What a realization depends on besides its seed and the chromosome: not the replicate
        policy, and not the list of chromosomes (each chromosome's history is keyed by its name,
        so adding a chromosome leaves the others as they were)."""
        d = self.to_dict()
        for k in ("library_size", "realization", "kind", "chromosomes", "shortfall_policy"):
            d.pop(k, None)
        if d.get("runin") is None:      # added in stage 1c: older recipes keep their digests
            d.pop("runin", None)
        if not d.get("handoff_curve"):  # added with regional histories: same reason
            d.pop("handoff_curve", None)
        if d.get("mutation_scale") == 1.0:
            d.pop("mutation_scale", None)
        if d.get("dtwf_threshold") == _hist.ADAPTIVE_DTWF_THRESHOLD:
            d.pop("dtwf_threshold", None)
        return d

    def _ancestry_content(self) -> dict:
        """Ancestry-only content (independent of mutation_rate and mutation_scale)."""
        d = self._history_content()
        d.pop("mutation_rate", None)
        d.pop("mutation_scale", None)
        return d

    def dtwf_window(self, demography=None) -> float | None:
        """Generations of the DTWF window above the hand-off (``recent_model``; ``"auto"``
        resolved by `histories.dtwf_window` or the named history's default, ``"short"`` gives
        30 generations, ``"adaptive"`` stops when ``k_t / (2 N_t) < dtwf_threshold``); None:
        Hudson only."""
        if self.recent_model is None:
            return None
        t = self.recent_model[1]
        if t == "short":
            return float(_hist.DEFAULT_SHORT_DTWF_WINDOW)
        if t == "adaptive":
            dem = self.demography_model() if demography is None else demography
            return _hist.adaptive_dtwf_window(dem, self.samples, threshold=self.dtwf_threshold)
        if t != "auto":
            return float(t)
        if _hist.is_named(self.model):
            default_w = _hist.history(self.model).default_dtwf_window
            if default_w is not None:
                if default_w == "adaptive":
                    dem = self.demography_model() if demography is None else demography
                    return _hist.adaptive_dtwf_window(dem, self.samples,
                                                      threshold=self.dtwf_threshold)
                return float(default_w)
        dem = self.demography_model() if demography is None else demography
        return _hist.dtwf_window(dem, list(self.samples))

    def ancestry_recipe(self, seed: int, chrom: str, versions: dict | None = None) -> dict:
        """The unmutated ancestry recipe of chromosome ``chrom`` (for ``{anc_digest}.anc.tsz``)."""
        return {"format": TS_RECIPE_FORMAT, "stage": "ancestry",
                "history": self._ancestry_content(),
                "chromosome": _chrom_id(chrom), "seed": int(seed),
                "versions": versions if versions is not None
                else _versions(self._uses_stdpopsim())}

    def recipe(self, seed: int, chrom: str, versions: dict | None = None) -> dict:
        """The recipe of chromosome ``chrom`` of the realization with ``seed``: what its digest
        covers."""
        return {"format": TS_RECIPE_FORMAT, "history": self._history_content(),
                "chromosome": _chrom_id(chrom), "seed": int(seed),
                "versions": versions if versions is not None
                else _versions(self._uses_stdpopsim())}

    def library_seed(self, member: int) -> int:
        """Seed of library member ``member`` (a function of the spec alone; independent of
        ``mutation_scale`` so scaled array views and full WGS runs share ancestry)."""
        h = self._history_content()
        h.pop("mutation_scale", None)
        return _derive(_sha({"format": TS_RECIPE_FORMAT, "history": h}), int(member))

    def simulate_ancestry(self, seed: int, chrom: str):
        """Simulate the unmutated ancestry tree sequence of chromosome ``chrom``."""
        msprime = require("msprime", "coalescent")
        key = _name_key(_chrom_id(chrom))
        a_seed = _derive(seed, key, 0)
        dem = self.demography_model()
        window = self.dtwf_window(dem)
        model = None
        if window is not None:
            model = [msprime.DiscreteTimeWrightFisher(duration=window),
                     msprime.StandardCoalescent()]
        return msprime.sim_ancestry(
            samples={k: int(v) for k, v in self.samples.items()},
            demography=dem, recombination_rate=self.rate_map(chrom),
            model=model, random_seed=a_seed, discrete_genome=True,
            record_provenance=False)       # it would hold the whole genetic map; the recipe is
        #                                  # the provenance

    def mutate_ancestry(self, ts_anc, seed: int, chrom: str):
        """Overlay binary mutations on an unmutated ancestry tree sequence ``ts_anc``."""
        msprime = require("msprime", "coalescent")
        key = _name_key(_chrom_id(chrom))
        m_seed = _derive(seed, key, 1)
        return msprime.sim_mutations(ts_anc, rate=self._effective_mutation_rate(),
                                     random_seed=m_seed, model=msprime.BinaryMutationModel(),
                                     discrete_genome=True)

    def simulate(self, seed: int, chrom: str):
        """Simulate chromosome ``chrom`` of the realization with ``seed``: a tskit.TreeSequence
        whose samples are the founders (individual ``i`` has nodes ``2 i``, ``2 i + 1``)."""
        return self.mutate_ancestry(self.simulate_ancestry(seed, chrom), seed, chrom)

    # -- realization ----------------------------------------------------------------------

    def realization_of(self, rng: np.random.Generator | None) -> dict:
        """Which realization a population with founders' stream ``rng`` uses: ``{"policy",
        "member", "seed"}`` (draws from ``rng`` for independent draws and unpinned libraries)."""
        if self.realization is not None:
            k = int(self.realization)
            return {"policy": "library", "member": k, "seed": self.library_seed(k)}
        if self.library_size is not None:
            k = int(rng.integers(self.library_size))
            return {"policy": "library", "member": k, "seed": self.library_seed(k)}
        return {"policy": "independent", "member": None,
                "seed": int(rng.integers(1, _SEED_MAX + 1))}

    def layout(self, rng: np.random.Generator) -> Founders | None:
        """The founders without alleles (`FounderSpec.layout`), with no history simulated.
        msprime lists the sampled individuals deme by deme in the order of ``samples``, so
        founder ``i``'s deme is known without the history (checked against `make` in the
        tests): deme ``k`` holds the next ``samples[k]`` founders."""
        from .base import NoAlleles

        counts = [int(v) for v in self.samples.values()]
        deme = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        return Founders(NoAlleles(2 * int(sum(counts))), deme, [str(k) for k in self.samples],
                        np.zeros(0))

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        raise TypeError("founders.Coalescent supplies its own map: use make(genome_slot, rng) "
                        "(a Population does), with the genome slot a site selection")

    def amplify(self, n_target: int, *, amplify_generations: int = 4,
                growth: Literal["geometric", "final"] = "geometric",
                allow_uk_fitted: bool = False) -> "AmplifiedCoalescent":
        """Wrap this coalescent panel in an `AmplifiedCoalescent` expanding to ``n_target``
        founders via ``amplify_generations`` generations of panmictic Wright-Fisher."""
        return AmplifiedCoalescent(
            base=self,
            n_target=int(n_target),
            amplify_generations=int(amplify_generations),
            growth=growth,
            allow_uk_fitted=bool(allow_uk_fitted),
        )

    def make(self, genome, rng: np.random.Generator, *, cache_bytes: int = CACHE_BYTES,
             ts_bytes: int = TS_BYTES, search: tuple = (), realization: dict | None = None,
             versions: dict | None = None, **_) -> tuple[GenomeMap, Founders]:
        """The founders' map and founders (see the module docstring).

        ``genome`` is the genome slot (`study.genome.Sites`, its dict, or None for the default
        selection). ``search`` lists directories searched for the tree sequences before the
        cache (a save's ``founders_ts``); ``realization`` and ``versions`` replay a recorded
        realization (loading a save) instead of drawing one from ``rng``.
        """
        require("msprime", "coalescent")
        sites = _as_sites(genome)
        real = dict(realization) if realization is not None else self.realization_of(rng)
        cur = _versions(self._uses_stdpopsim())
        want = cur if versions is None else dict(versions)
        cache = cache_dir()
        names = [_chrom_id(c) for c in self.chromosomes]
        loaders, rate_maps, digests, anc_digests, simulated, ancestry_reused = [], [], [], [], [], []
        for name in names:
            digest = _sha(self.recipe(real["seed"], name, want))
            anc_digest = _sha(self.ancestry_recipe(real["seed"], name, want))
            fname = f"{digest}.tsz"
            anc_fname = f"{anc_digest}.anc.tsz"
            paths = [Path(d) / fname for d in search] + ([cache / fname] if cache else [])
            anc_paths = [Path(d) / anc_fname for d in search] + ([cache / anc_fname] if cache else [])
            load = _Loader(paths)
            if load.file is None:
                if want != cur:
                    from ..io.population import FounderRecipeError

                    raise FounderRecipeError(
                        f"the tree sequence of chromosome {name} (recipe {digest[:12]}...) is not "
                        f"cached and was simulated with {want}; this installation has {cur}, "
                        "which may simulate a different history. Install those versions, or "
                        "restore the cached tree sequence")
                anc_load = _Loader(anc_paths)
                if anc_load.file is not None:
                    ts_anc = anc_load()
                    ancestry_reused.append(name)
                else:
                    ts_anc = self.simulate_ancestry(real["seed"], name)
                    if cache is not None:
                        _write_tsz(ts_anc, cache / anc_fname)
                        with open(cache / f"{anc_digest}.anc.json", "w", encoding="utf-8") as fh:
                            json.dump(self.ancestry_recipe(real["seed"], name, want), fh, indent=1)
                ts = self.mutate_ancestry(ts_anc, real["seed"], name)
                del ts_anc
                if cache is not None:
                    _write_tsz(ts, cache / fname)
                    with open(cache / f"{digest}.json", "w", encoding="utf-8") as fh:
                        json.dump(self.recipe(real["seed"], name, want), fh, indent=1)
                    loaders.append(_FirstThen(_Loader(paths), ts))
                else:
                    loaders.append(_Loader([], ts=ts))
                simulated.append(name)
            else:
                loaders.append(load)
            rate_maps.append(self.rate_map(name))
            digests.append(digest)
            anc_digests.append(anc_digest)
        first = None
        meta0 = (None if cache is None or isinstance(loaders[0], _FirstThen)
                 else _read_meta(loaders[0].file))
        if meta0 is not None:
            samples = meta0["samples"]
            deme, found = meta0["deme"], meta0["deme_names"]
        else:
            first = loaders[0]()
            samples = np.asarray(first.samples(), dtype=np.int32)
            deme, found = _deme_of_samples(first, samples)
        order = list(self.samples)
        # founders' demes in the order of ``samples``
        remap = np.array([order.index(n) for n in found], dtype=np.int32)
        deme = remap[deme]
        prov = {"kind": "coalescent", "realization": real, "versions": want,
                "digests": dict(zip(names, digests)),
                "ancestry_digests": dict(zip(names, anc_digests)),
                "simulated": simulated,
                "ancestry_reused": ancestry_reused,
                "dtwf_window": self.dtwf_window()}
        if self.mutation_scale != 1.0:
            prov["mutation_scale"] = float(self.mutation_scale)
        try:
            return _build(names, loaders, rate_maps, samples, deme, order, sites,
                          cache_bytes=cache_bytes, ts_bytes=ts_bytes,
                          keep_loaded=cache is None, provenance=prov, first=first,
                          meta_cache_dir=cache,
                          strict_array=(self.mutation_scale != 1.0))
        except ArrayShortfallError as exc:
            if self.mutation_scale != 1.0 and self.shortfall_policy == "fallback":
                log.warning(
                    "mutation_scale=%g caused array shortfall (%s); falling back to "
                    "mutation_scale=1.0 (reusing cached ancestry)",
                    self.mutation_scale, exc,
                )
                return self.replace(mutation_scale=1.0).make(
                    genome, rng, cache_bytes=cache_bytes, ts_bytes=ts_bytes,
                    search=search, realization=real, versions=versions,
                )
            raise ArrayShortfallError(
                f"mutation_scale={self.mutation_scale:g}: {exc}; increase mutation_scale to 1.0 "
                "or set shortfall_policy='fallback'"
            ) from exc


class _FirstThen:
    """A loader that returns a just-simulated tree sequence once (for counting) and then loads
    from its files."""

    def __init__(self, load: _Loader, first) -> None:
        self.load = load
        self.first = first

    def __call__(self):
        if self.first is not None:
            ts, self.first = self.first, None
            return ts
        return self.load()

    @property
    def file(self) -> Path | None:
        return self.load.file


# ---------------------------------------------------------------------------------------------
# TreeSequence (made elsewhere)
# ---------------------------------------------------------------------------------------------

class TreeSequence(FounderSpec, kind="tree_sequence"):
    """Founders that are the samples of tree sequences made elsewhere (SLiM, a file; D-0149).

    Parameters
    ----------
    paths : tuple of str
        One tree sequence (``.trees``, or ``.tsz`` compressed by tszip) per chromosome, all with
        the same sample nodes.
    chromosomes : tuple of str, optional
        The chromosomes' names (for a stdpopsim genetic map, its chromosome ids); default
        ``"1"``, ``"2"``, ...
    genetic_map : str, optional
        stdpopsim genetic map whose cumulative rates give the sites' cM positions; None: the
        uniform ``recombination_rate``.
    recombination_rate : float, optional
        Per bp per generation, for a uniform map.
    species : str
    samples : (K,) int array, optional
        The sample nodes that are the founder haplotypes, two per founder (default: every
        sample node, in order).
    sha256 : tuple of str, optional
        The files' SHA-256, checked when given (a saved population records them).

    Alleles are 0/1 states (a site's genotype is the index of the node's state among ``"0"``
    and ``"1"``); a tree sequence with other allele labels (nucleotides) must be recoded first.
    """

    paths: tuple[str, ...]
    chromosomes: tuple[str, ...] | None = None
    genetic_map: str | None = None
    recombination_rate: float | None = None
    species: str = "HomSap"
    samples: NDArray[np.int64] | None = None
    sha256: tuple[str, ...] | None = None

    supplies_map = True

    def validate(self):
        if not self.paths:
            raise ValueError("paths must name at least one tree sequence")
        if self.chromosomes is not None and len(self.chromosomes) != len(self.paths):
            raise ValueError("give one chromosome name per path")
        if (self.genetic_map is None) == (self.recombination_rate is None):
            raise ValueError("give a genetic_map or a uniform recombination_rate (one of them)")
        if self.samples is not None and (self.samples.ndim != 1 or self.samples.size < 2
                                         or self.samples.size % 2):
            raise ValueError("samples must be an even number (>= 2) of node ids")
        if self.sha256 is not None and len(self.sha256) != len(self.paths):
            raise ValueError("give one sha256 per path")

    def _names(self) -> list[str]:
        return ([_chrom_id(c) for c in self.chromosomes] if self.chromosomes is not None
                else [str(i + 1) for i in range(len(self.paths))])

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        raise TypeError("founders.TreeSequence supplies its own map: use make(genome_slot, rng)")

    def make(self, genome, rng=None, *, cache_bytes: int = CACHE_BYTES, ts_bytes: int = TS_BYTES,
             search: tuple = (), **_) -> tuple[GenomeMap, Founders]:
        """The founders' map and founders. ``rng`` is not used (nothing is drawn); ``search``
        lists directories searched (by file name) before the paths themselves."""
        require("tskit", "coalescent")
        sites = _as_sites(genome)
        names = self._names()
        loaders, rate_maps, digests = [], [], []
        for i, (name, p) in enumerate(zip(names, self.paths)):
            p = Path(p)
            load = _Loader([Path(d) / p.name for d in search] + [p])
            f = load.file
            if f is None:
                raise FileNotFoundError(f"tree sequence not found: {p}")
            digest = _file_sha(f)
            if self.sha256 is not None and digest != self.sha256[i]:
                from ..io.population import FounderRecipeError

                raise FounderRecipeError(f"{f}: content sha256 {digest[:12]}... differs from the "
                                         f"recorded {self.sha256[i][:12]}...")
            digests.append(digest)
            loaders.append(load)
            if self.genetic_map is None:
                ts_len = load().sequence_length
                rate_maps.append(_rate_map(None, self.species, name, ts_len,
                                           self.recombination_rate))
            else:
                rate_maps.append(_rate_map(self.genetic_map, self.species, name, None, None))
        first = loaders[0]()
        samples = (np.asarray(first.samples(), dtype=np.int32) if self.samples is None
                   else np.asarray(self.samples, dtype=np.int32))
        deme, deme_names = _deme_of_samples(first, samples)
        prov = {"kind": "tree_sequence", "files": dict(zip(names, map(str, self.paths))),
                "sha256": dict(zip(names, digests))}
        return _build(names, loaders, rate_maps, samples, deme, deme_names, sites,
                      cache_bytes=cache_bytes, ts_bytes=ts_bytes, keep_loaded=False,
                      provenance=prov, first=first)


def copy_tree_sequences(founders: Founders, dest) -> list[str]:
    """Copy the tree-sequence files of ``founders`` (from `Coalescent` or `TreeSequence`) into
    the directory ``dest``; returns the file names. A tree sequence held only in memory (cache
    disabled) is written there."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    haps = getattr(founders.haplotypes, "source", founders.haplotypes)
    prov = getattr(haps, "provenance", {})
    digests = prov.get("digests") or {}
    for src in haps.chromosomes:
        load = src.load
        f = getattr(load, "file", None)
        if f is not None:
            target = dest / f.name
            if not target.exists():
                shutil.copyfile(f, target)
            out.append(f.name)
            continue
        digest = digests.get(src.name)
        if digest is None:
            raise ValueError(f"chromosome {src.name}: no file and no recipe digest to name one")
        target = dest / f"{digest}.tsz"
        _write_tsz(src.get(), target)
        out.append(target.name)
    return out


# ---------------------------------------------------------------------------------------------
# AmplifiedCoalescent (opt-in panmictic WF expansion for non-uk_fitted stress tests)
# ---------------------------------------------------------------------------------------------

def _mosaic_allele_counts(mp: GenomeMap, base: FounderHaplotypes, mosaic) -> np.ndarray:
    """Exact allele-1 count across all amplified haplotypes of ``mosaic`` at every site of ``mp``,
    sweeping copy weights over the smaller ``base`` panel instead of decoding all target rows."""
    M = int(mp.n_sites)
    K_base = int(base.n_haplotypes)
    ticks = np.asarray(mp.ticks, dtype=np.int64)
    offsets = np.asarray(mosaic.offsets, dtype=np.int64)
    left = np.asarray(mosaic.left, dtype=np.int64)
    founder = np.asarray(mosaic.founder, dtype=np.int32)
    n_seg = left.size
    if n_seg == 0 or M == 0:
        return np.zeros(M, dtype=np.int64)
    s0 = np.searchsorted(ticks, left, side="left")
    s1 = np.empty(n_seg, dtype=np.int64)
    s1[:-1] = s0[1:]
    s1[offsets[1:] - 1] = M
    valid = s0 < s1
    s0_v, s1_v, f_v = s0[valid], s1[valid], founder[valid]
    ev_site = np.concatenate([s0_v, s1_v])
    ev_fnd = np.concatenate([f_v, f_v])
    ev_delta = np.concatenate([np.ones(s0_v.size, dtype=np.int32),
                               -np.ones(s1_v.size, dtype=np.int32)])
    in_range = ev_site < M
    ev_site, ev_fnd, ev_delta = ev_site[in_range], ev_fnd[in_range], ev_delta[in_range]
    order = np.argsort(ev_site, kind="stable")
    ev_site, ev_fnd, ev_delta = ev_site[order], ev_fnd[order], ev_delta[order]

    counts = np.zeros(M, dtype=np.int64)
    w_cur = np.zeros(K_base, dtype=np.int64)
    ev_ptr = 0
    step = max(64, min(4096, (2**24) // max(1, K_base)))
    for a in range(0, M, step):
        b = min(M, a + step)
        blk = base.block(a, b)
        ev_end = int(np.searchsorted(ev_site, b, side="left"))
        pos = a
        while ev_ptr < ev_end:
            s_ev = int(ev_site[ev_ptr])
            if s_ev > pos:
                counts[pos:s_ev] = w_cur @ blk[:, pos - a:s_ev - a]
                pos = s_ev
            j = ev_ptr
            while j < ev_end and ev_site[j] == s_ev:
                w_cur[ev_fnd[j]] += ev_delta[j]
                j += 1
            ev_ptr = j
        if pos < b:
            counts[pos:b] = w_cur @ blk[:, pos - a:b - a]
    return counts


class AmplifiedHaplotypes(FounderHaplotypes):
    """Lazy `FounderHaplotypes` representing ``n_target`` founders amplified from a smaller
    base founder panel via a composed recombination `Mosaic`."""

    def __init__(self, map: GenomeMap, base: FounderHaplotypes, mosaic,
                 counts: np.ndarray | None = None) -> None:
        self._map = map
        self._base = base
        self._mosaic = mosaic
        self._n_haps = int(mosaic.n_haps)
        self._n_sites = int(map.n_sites)
        self._bits = None
        self._alleles = None
        if counts is None:
            counts = _mosaic_allele_counts(self._map, self._base, self._mosaic)
        self._counts = np.ascontiguousarray(counts, dtype=np.int64)
        self.decode_width = getattr(base, "decode_width", 4096)

    @property
    def packed(self) -> bool:
        return True

    @property
    def lazy(self) -> bool:
        return True

    @property
    def source(self) -> FounderHaplotypes:
        return self._base

    @property
    def mosaic(self):
        return self._mosaic

    @property
    def nbytes(self) -> int:
        m = self._mosaic
        mos_bytes = m.offsets.nbytes + m.left.nbytes + m.founder.nbytes
        return int(self._base.nbytes + mos_bytes + self._counts.nbytes)

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        from ..genome.store import decode_mosaic

        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
            if rows.size == 0 or start == stop:
                return np.empty((rows.size, stop - start), dtype=np.uint8)
            mos = self._mosaic.take(rows)
        else:
            if start == stop:
                return np.empty((self._n_haps, 0), dtype=np.uint8)
            mos = self._mosaic
        return decode_mosaic(self._map, self._base, mos,
                             sites=np.arange(start, stop, dtype=np.int64))

    def take(self, sites, rows=None) -> np.ndarray:
        from ..genome.store import decode_mosaic

        sites = _as_index(sites, self._n_sites, "sites")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
            if rows.size == 0 or sites.size == 0:
                return np.empty((rows.size, sites.size), dtype=np.uint8)
            mos = self._mosaic.take(rows)
        else:
            if sites.size == 0:
                return np.empty((self._n_haps, 0), dtype=np.uint8)
            mos = self._mosaic
        return decode_mosaic(self._map, self._base, mos, sites=sites)

    def allele_freq(self, sites=None) -> np.ndarray:
        if sites is None:
            return self._counts / self._n_haps
        sites = _as_index(sites, self._n_sites, "sites")
        return self._counts[sites] / self._n_haps

    def __repr__(self) -> str:
        return (f"AmplifiedHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, "
                f"base_haplotypes={self._base.n_haplotypes}, segments={self._mosaic.n_segments})")


class AmplifiedCoalescent(FounderSpec, kind="amplified_coalescent"):
    """Opt-in helper expanding a smaller `Coalescent` panel to ``n_target`` founders via
    ``amplify_generations`` generations of panmictic two-sex Wright-Fisher reproduction.

    Intended for non-``uk_fitted`` stress tests where simulating ``n_target`` coalescent
    founders directly is unnecessary; reports the exact analytical extra background kinship
    (approximately ``k / (2 * N_base)`` for constant size ``N_base``).
    """

    base: Coalescent
    n_target: int
    amplify_generations: int = 4
    growth: Literal["geometric", "final"] = "geometric"
    allow_uk_fitted: bool = False

    supplies_map = True

    def validate(self):
        if self.n_target < 2:
            raise ValueError(f"n_target must be >= 2, got {self.n_target}")
        if self.amplify_generations < 1:
            raise ValueError(f"amplify_generations must be >= 1, got {self.amplify_generations}")
        if self.base.n < 2:
            raise ValueError(f"base coalescent panel must have >= 2 founders, got {self.base.n}")
        if len(self.base.samples) != 1:
            raise ValueError("AmplifiedCoalescent requires a single-deme base Coalescent panel")
        if (self.base.model is not None and str(self.base.model).startswith("uk_fitted")
                and not self.allow_uk_fitted):
            raise ValueError(
                f"AmplifiedCoalescent is intended for non-uk_fitted stress tests (amplification "
                f"adds background kinship ~k/(2*N_base) to {self.base.model!r}); pass "
                "allow_uk_fitted=True to override"
            )

    @property
    def n(self) -> int:
        return int(self.n_target)

    def schedule(self) -> tuple[int, ...]:
        """Diploid population sizes ``(N_0, N_1, ..., N_k)`` across the ``k`` amplification steps."""
        n0, nk, k = int(self.base.n), int(self.n_target), int(self.amplify_generations)
        if self.growth == "final":
            return (n0,) * k + (nk,)
        ratio = nk / n0
        sizes = [n0]
        for t in range(1, k):
            sizes.append(max(2, int(round(n0 * (ratio ** (t / k))))))
        sizes.append(nk)
        return tuple(sizes)

    def expected_extra_kinship(self) -> float:
        """Exact analytical extra background kinship between two distinct amplified founders
        from the two-sex panmictic WF amplification schedule."""
        theta, F = 0.0, 0.0
        for n_t in self.schedule()[:-1]:
            nf = n_t // 2
            nm = n_t - nf
            ne = 4.0 * nf * nm / (nf + nm)
            theta, F = (1.0 + F) / (2.0 * ne) + (1.0 - 1.0 / ne) * theta, theta
        return float(theta)

    def kinship_report(self) -> dict[str, Any]:
        """Summary of amplification schedule and analytical extra background kinship."""
        k = int(self.amplify_generations)
        n_base = int(self.base.n)
        return {
            "n_base": n_base,
            "n_target": int(self.n_target),
            "amplify_generations": k,
            "growth": self.growth,
            "schedule": list(self.schedule()),
            "extra_kinship": self.expected_extra_kinship(),
            "approx_k_over_2n_base": float(k / (2.0 * n_base)),
        }

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        raise TypeError("founders.AmplifiedCoalescent supplies its own map: use make(genome, rng)")

    def make(self, genome, rng: np.random.Generator, **kw) -> tuple[GenomeMap, Founders]:
        from ..genome.mosaic import Mosaic, compose
        from ..genome.transmission import draw_transmission

        r_base, r_amp = rng.spawn(2)
        mp, base_f = self.base.make(genome, r_base, **kw)
        sched = self.schedule()
        mosaic = Mosaic.identity(2 * sched[0])
        for t in range(len(sched) - 1):
            n_cur, n_nxt = sched[t], sched[t + 1]
            n_f = n_cur // 2
            mothers = r_amp.integers(0, n_f, size=n_nxt, dtype=np.int64)
            fathers = r_amp.integers(n_f, n_cur, size=n_nxt, dtype=np.int64)
            pog = np.empty(2 * n_nxt, dtype=np.int64)
            pog[0::2] = mothers
            pog[1::2] = fathers
            trans = draw_transmission(mp, 2 * n_nxt, r_amp)
            mosaic = compose(mosaic, pog, trans)
        haps = AmplifiedHaplotypes(mp, base_f.haplotypes, mosaic)
        base_prov = getattr(base_f.haplotypes, "provenance", {}) or {}
        haps.provenance = {**base_prov, "amplification": self.kinship_report()}
        deme = np.zeros(self.n_target, dtype=np.int32)
        return mp, Founders(haps, deme, list(base_f.deme_names), haps.allele_freq())


def amplify_coalescent(base: Coalescent, n_target: int, *, amplify_generations: int = 4,
                       growth: Literal["geometric", "final"] = "geometric",
                       allow_uk_fitted: bool = False) -> AmplifiedCoalescent:
    """Convenience constructor for `AmplifiedCoalescent`."""
    return base.amplify(n_target, amplify_generations=amplify_generations,
                        growth=growth, allow_uk_fitted=allow_uk_fitted)
