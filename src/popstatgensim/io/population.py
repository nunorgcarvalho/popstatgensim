"""Saving and loading a `Population` as explicit arrays and JSON (design sections 3 and 9).

A saved population is a directory::

    <path>/
      manifest.json       format, versions, the population's spec, every piece of JSON state,
                          and the dtype, shape and SHA-256 of every array
      log.json            pop.log (per-generation diagnostics, recorder outputs, timing)
      map.npz             chrom, pos_bp, pos_cm, chrom_cm (and, for sex-specific maps given
                          as arrays, pos_cm_female, pos_cm_male, chrom_cm_female, chrom_cm_male)
      founders.npz        haplotypes (bit-packed along sites; absent in recipe form), deme,
                          freq, founder and site attribute columns
      tables.npz          the individual table (one row per individual, all generations) and
                          the union table
      genome.npz          every generation's transmission record and, at mutation rate > 0,
                          its de novo mutations; for a dense store also the retained
                          generations' haplotypes (bit-packed) and origins
      values.npz          every stored (trait, component) column
      architecture.npz    p0, deme coordinates, per-component causal sites and effects, Field
                          features
      coords.npz          deme coordinates in force when each generation was born

This is **saved state, not a replay**: loading reads the arrays back, composes the mosaic cache
from the founders and the transmission records (a few dozen integers per meiosis; no mating,
no trait evaluation, no random draws) and rebuilds the tables, values and realized architecture
as they were. The spec (`Population.spec`) is kept in the manifest for provenance and for
`Population.from_spec`, but it is not used to load. A loaded population is indistinguishable
from the saved one: same tables, values, genotypes, log and spec, and `run` continues with the
same draws, because every random stream is a pure function of the seed and the stream's name
and key (`core.Streams`), so no generator state needs saving.

**Founders: recipe or alleles.** By default (``founders="auto"``) a population whose founders
came from a frequency-model or copying spec (`Independent`, `Structured`, `Copying`) is saved in
*recipe form*: the founder alleles are not written. The manifest holds the spec, the seed, the
founder stream key, the recipe-format and founder-stream versions and a fingerprint of a fixed
sample of the alleles; loading regenerates the alleles from the same stream (on demand, with
``storage_options["lazy_founders"]``) and checks the fingerprint, the founders' demes, reference
frequencies and attributes against the saved ones. The result is the same bits as the saved
population's alleles. A file whose recipe format or founder-stream version this package does not
have, or whose regenerated alleles do not match, fails loudly (`FounderRecipeError`); alleles are
never silently regenerated differently. ``founders="alleles"`` writes the alleles in full (for
archives and other tools; needed for populations whose founders were given as arrays).

Arrays are written with `numpy.savez` and read with ``allow_pickle=False``; nothing is pickled.
Keys inside the ``.npz`` files are positional (``v0``, ``v1``, ...) where names are user-given
(traits, components, attributes); the manifest maps them back.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from . import _json

__all__ = ["FORMAT", "FORMAT_VERSION", "RECIPE_FORMAT", "FounderRecipeError", "save_population", "load_population", "write_population",
           "read_population", "read_manifest"]

FORMAT = "popstatgensim.population"
FORMAT_VERSION = 3
#: Version of the founder recipe layout written to (and read from) the manifest.
RECIPE_FORMAT = 1
#: Founder-spec kinds whose alleles are a pure function of (spec, map, seed, stream key).
_RECIPE_KINDS = ("independent", "structured", "copying")
#: Founder-spec kinds that supply their map from tree sequences: saved as a recipe with the tree
#: sequences next to it (``founders_ts/``).
_TS_KINDS = ("coalescent", "tree_sequence")
_TS_DIR = "founders_ts"
_FINGERPRINT_ROWS, _FINGERPRINT_SITES = 512, 4096
_FINGERPRINT_TS_SITES = 32


class FounderRecipeError(ValueError):
    """A saved founder recipe cannot be used here (incompatible version, or the regenerated
    alleles differ from the saved population's)."""

#: Rows of founder haplotypes packed per chunk (bounds the unpacked temporary).
_PACK_BYTES = 2**26
_SEX_MAP_ARRAYS = ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male")


# ---------------------------------------------------------------------------------------------
# public entry points (thin wrappers of the Population methods)
# ---------------------------------------------------------------------------------------------

def save_population(pop, path, *, overwrite: bool = False, compress: bool = False,
                    founders: str = "auto") -> Path:
    """Save ``pop`` to the directory ``path``; same as ``pop.save(path)``."""
    return pop.save(path, overwrite=overwrite, compress=compress, founders=founders)


def load_population(path, *, verify: bool = True, lazy_founders: bool | None = None):
    """Load a population saved by `save_population`; same as ``Population.load(path)``."""
    from ..simulation.population import Population

    return Population.load(path, verify=verify, lazy_founders=lazy_founders)


def read_manifest(path) -> dict:
    """The manifest of a saved population (plain JSON; ``"state"`` still encoded)."""
    p = Path(path) / "manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"{path} is not a saved population (no manifest.json)")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("format") != FORMAT:
        raise ValueError(f"{path}: not a saved popstatgensim population (format "
                         f"{m.get('format')!r})")
    if int(m.get("format_version", 0)) > FORMAT_VERSION:
        raise ValueError(f"{path}: saved with format version {m['format_version']}, newer than "
                         f"this package reads ({FORMAT_VERSION}); upgrade popstatgensim")
    return m


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def _sha256(a: np.ndarray) -> str:
    h = hashlib.sha256()
    a = np.ascontiguousarray(a)
    h.update(memoryview(a.reshape(-1).view(np.uint8)) if a.size else b"")
    return h.hexdigest()


class _Writer:
    """Collects arrays per file, then writes them and records dtype, shape and checksum."""

    def __init__(self, root: Path, compress: bool) -> None:
        self.root = root
        self.compress = compress
        self.files: dict[str, dict[str, np.ndarray]] = {}

    def add(self, file: str, key: str, a) -> None:
        a = np.ascontiguousarray(a)
        if a.dtype.hasobject:
            raise TypeError(f"{file}:{key}: object arrays cannot be saved")
        self.files.setdefault(file, {})[key] = a

    def write(self) -> dict:
        meta = {}
        for file, arrays in self.files.items():
            with open(self.root / file, "wb") as fh:
                (np.savez_compressed if self.compress else np.savez)(fh, **arrays)
            meta[file] = {k: {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": _sha256(a)}
                          for k, a in arrays.items()}
        return meta


class _Reader:
    """Reads arrays back with ``allow_pickle=False``, checking dtype, shape and checksum."""

    def __init__(self, root: Path, meta: dict, verify: bool) -> None:
        self.root, self.meta, self.verify = root, meta, verify
        self._open: dict[str, Any] = {}

    def has(self, file: str, key: str) -> bool:
        return key in self.meta.get(file, {})

    def get(self, file: str, key: str) -> np.ndarray:
        info = self.meta.get(file, {}).get(key)
        if info is None:
            raise KeyError(f"{file}: no array {key!r} in the manifest")
        z = self._open.get(file)
        if z is None:
            z = self._open[file] = np.load(self.root / file, allow_pickle=False)
        a = z[key]
        if a.dtype.str != info["dtype"] or list(a.shape) != info["shape"]:
            raise ValueError(f"{file}:{key}: stored as {a.dtype.str} {list(a.shape)}, manifest "
                             f"says {info['dtype']} {info['shape']}")
        if self.verify and _sha256(a) != info["sha256"]:
            raise ValueError(f"{file}:{key}: checksum mismatch (the file was modified or "
                             "corrupted)")
        return a

    def close(self) -> None:
        for z in self._open.values():
            z.close()
        self._open.clear()


def _pack_founders(fh) -> np.ndarray:
    """(K, ceil(M/8)) uint8 ``np.packbits`` of the founder alleles, packed in row chunks."""
    k, m = fh.n_haplotypes, fh.n_sites
    out = np.empty((k, (m + 7) // 8), dtype=np.uint8)
    step = max(1, _PACK_BYTES // max(m, 1))
    for r0 in range(0, k, step):
        rows = np.arange(r0, min(k, r0 + step), dtype=np.int64)
        out[r0:r0 + rows.size] = np.packbits(fh.block(0, m, rows), axis=1)
    return out


def _fingerprint(fh, *, head: int | None = None) -> str:
    """SHA-256 of the alleles at a fixed sample of founder haplotypes and sites (evenly spaced,
    at most 512 x 4096; the whole store when smaller; or the first ``head`` sites when given)."""
    k, m = fh.n_haplotypes, fh.n_sites
    rows = np.unique(np.linspace(0, k - 1, min(k, _FINGERPRINT_ROWS)).astype(np.int64))
    if head is not None:
        sites = np.arange(min(m, int(head)), dtype=np.int64)
    else:
        sites = np.unique(np.linspace(0, m - 1, min(m, _FINGERPRINT_SITES)).astype(np.int64))
    a = np.ascontiguousarray(fh.take(sites, rows), dtype=np.uint8)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _recipe_ok(pop) -> bool:
    spec = pop.founder_spec
    return spec is not None and getattr(spec, "kind", None) in _RECIPE_KINDS + _TS_KINDS


def _ts_founders(pop) -> bool:
    spec = pop.founder_spec
    return spec is not None and getattr(spec, "kind", None) in _TS_KINDS


def _founder_recipe(pop) -> dict:
    from ..founders.base import FOUNDER_STREAM_VERSION

    rng = pop.streams.get("founders")
    if _ts_founders(pop):
        prov = getattr(pop.founders.haplotypes, "provenance", None) or {}
        return {"recipe_format": RECIPE_FORMAT, "tree_sequence": True,
                "seed": int(pop.seed), "founder_draw": pop._initial.get("founder_draw"),
                "n_haplotypes": int(pop.founders.haplotypes.n_haplotypes),
                "spec": pop.founder_spec.to_dict(),
                "genome_slot": pop._genome_slot.to_dict(),
                "provenance": json.loads(json.dumps(prov, default=_json_default)),
                "popstatgensim": _version(), "numpy": np.__version__,
                "fingerprint_scope": "head",
                "fingerprint": _fingerprint(pop.founders.haplotypes, head=_FINGERPRINT_TS_SITES)}
    return {"recipe_format": RECIPE_FORMAT, "founder_stream": FOUNDER_STREAM_VERSION,
            "seed": int(pop.seed), "founder_draw": pop._initial.get("founder_draw"),
            "bit_generator": type(rng.bit_generator).__name__,
            "n_haplotypes": int(pop.founders.haplotypes.n_haplotypes),
            "spec": pop.founder_spec.to_dict(),
            "popstatgensim": _version(), "numpy": np.__version__,
            "fingerprint": _fingerprint(pop.founders.haplotypes)}


def _json_default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON: {type(x).__name__}")


def _regenerate_ts_founders(recipe: dict, mp, storage_options: dict, path):
    """Founders from tree sequences: the saved ones (``founders_ts/``), else the cache, else a
    re-simulation with the recorded versions (refused with others)."""
    from ..core.rng import Streams
    from ..founders.base import FounderSpec
    from ..founders.lazy import BULK_BYTES

    spec = FounderSpec.from_dict(recipe["spec"])
    prov = recipe.get("provenance") or {}
    streams = Streams(recipe["seed"])
    draw = recipe["founder_draw"]
    rng = streams.get("founders") if draw is None else streams.get("founders", draw)
    kw = {"search": (Path(path) / _TS_DIR,),
          "cache_bytes": int(storage_options.get("founder_cache_bytes", BULK_BYTES))}
    if recipe["spec"].get("kind") == "coalescent":
        kw.update(realization=prov.get("realization"), versions=prov.get("versions"))
    mp2, f = spec.make(recipe["genome_slot"], rng, **kw)
    same = (mp2.n_sites == mp.n_sites
            and all(np.array_equal(getattr(mp2, k), getattr(mp, k))
                    for k in ("chrom", "pos_bp", "pos_cm", "chrom_cm")))
    if not same:
        raise FounderRecipeError(f"{path}: the founders' map rebuilt from the saved tree sequences "
                                 "differs from the saved map; refusing to continue")
    from ..founders.treeseq import apply_tile_option

    apply_tile_option(f, storage_options.get("founder_tiles"))
    return f


def _regenerate_founders(recipe: dict, fs: dict, mp, storage: str, storage_options: dict,
                         lazy: bool | None, path):
    """The founders of a saved recipe: the spec's draw from the saved seed and stream key."""
    from ..core.rng import Streams
    from ..founders.base import FOUNDER_STREAM_VERSION, FounderSpec

    if recipe.get("tree_sequence"):
        if int(recipe.get("recipe_format", 0)) != RECIPE_FORMAT:
            raise FounderRecipeError(f"{path}: founder recipe format {recipe.get('recipe_format')}; "
                                     f"this package reads {RECIPE_FORMAT}")
        return _regenerate_ts_founders(recipe, mp, storage_options, path)

    if int(recipe.get("recipe_format", 0)) != RECIPE_FORMAT:
        raise FounderRecipeError(
            f"{path}: founders saved as a recipe of format {recipe.get('recipe_format')} "
            f"(popstatgensim {recipe.get('popstatgensim')}); this package reads recipe format "
            f"{RECIPE_FORMAT}. Not regenerating founders that might differ; load it with the "
            "popstatgensim that wrote it and save with founders='alleles'")
    if int(recipe.get("founder_stream", -1)) != FOUNDER_STREAM_VERSION:
        raise FounderRecipeError(
            f"{path}: the founder recipe needs founder-stream version {recipe.get('founder_stream')} "
            f"(popstatgensim {recipe.get('popstatgensim')}); this package draws founders with "
            f"version {FOUNDER_STREAM_VERSION}, so the alleles would differ. Load it with the "
            "popstatgensim that wrote it and save with founders='alleles'")
    spec = FounderSpec.from_dict(recipe["spec"])
    draw = recipe["founder_draw"]
    streams = Streams(recipe["seed"])

    def rng():
        return streams.get("founders") if draw is None else streams.get("founders", draw)

    if type(rng().bit_generator).__name__ != recipe["bit_generator"]:
        raise FounderRecipeError(f"{path}: the founder stream's bit generator is "
                                 f"{type(rng().bit_generator).__name__} here, "
                                 f"{recipe['bit_generator']} in the file")
    use_lazy = (storage_options.get("lazy_founders", True) and storage == "mosaic"
                if lazy is None else bool(lazy) and storage == "mosaic")
    f = None
    if use_lazy:
        from ..founders.lazy import BULK_BYTES, lazy_founders

        f = lazy_founders(spec, mp, rng(),
                           bulk_bytes=int(storage_options.get("founder_cache_bytes", BULK_BYTES)))
    if f is None:
        f = spec.generate(mp, rng(), packed=fs["packed"])
    return f


def _check_regenerated(f, recipe: dict, deme_names, deme, freq, attrs: dict, site_attrs: dict,
                       path) -> None:
    head = _FINGERPRINT_TS_SITES if recipe.get("fingerprint_scope") == "head" else None
    ok = (f.haplotypes.n_haplotypes == recipe["n_haplotypes"]
          and list(f.deme_names) == list(deme_names)
          and np.array_equal(f.deme, deme)
          and np.array_equal(np.asarray(f.freq), freq)
          and set(f.attrs) == set(attrs) and set(f.site_attrs) == set(site_attrs)
          and all(np.array_equal(f.attrs[k], a) for k, a in attrs.items())
          and all(np.array_equal(f.site_attrs[k], a) for k, a in site_attrs.items())
          and _fingerprint(f.haplotypes, head=head) == recipe["fingerprint"])
    if not ok:
        raise FounderRecipeError(
            f"{path}: the founders regenerated from the saved recipe (written by popstatgensim "
            f"{recipe.get('popstatgensim')}, numpy {recipe.get('numpy')}) differ from the saved "
            "population's founders; refusing to continue with different alleles. Load it with "
            "the versions that wrote it and save with founders='alleles'")


def _spec_or_none(pop):
    from ..core.errors import SpecError

    try:
        return pop.spec()
    except SpecError:
        return None


def _replace_dir(tmp: Path, path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
        if not path.is_dir():
            raise FileExistsError(f"{path} exists and is not a directory")
        if any(path.iterdir()):
            try:
                read_manifest(path)
            except (FileNotFoundError, ValueError):
                raise FileExistsError(f"{path} is a non-empty directory that is not a saved "
                                      "population; refusing to replace it") from None
        old = path.with_name(f".{path.name}.old-{os.getpid()}")
        os.rename(path, old)
        os.rename(tmp, path)
        shutil.rmtree(old)
    else:
        os.rename(tmp, path)


# ---------------------------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------------------------

def write_population(pop, path, private: dict, *, overwrite: bool = False,
                     compress: bool = False, founders: str = "auto") -> Path:
    """Write ``pop`` to the directory ``path`` (called by `Population.save`).

    ``private`` carries the orchestrator's own bookkeeping that has no public accessor
    (``numbering``, ``pending_map``, ``deme_names``, ``coords``, ``initial``).

    ``founders``: ``"recipe"`` stores the founder alleles as a recipe (spec, seed, stream key,
    versions, fingerprint), ``"alleles"`` writes them out, ``"auto"`` (default) is a recipe
    where the founder spec is reproducible and alleles otherwise.
    """
    from ..genome.store import DenseStore, MosaicStore, genome_resolution
    from ..genome.transmission import Transmission

    if founders not in ("auto", "recipe", "alleles"):
        raise ValueError("founders must be 'auto', 'recipe' or 'alleles'")
    if founders == "recipe" and not _recipe_ok(pop):
        raise ValueError("this population's founders cannot be saved as a recipe (they were given "
                         "as arrays or by a spec without a reproducible draw); use "
                         "founders='alleles'")
    as_recipe = founders == "recipe" or (founders == "auto" and _recipe_ok(pop))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        w = _Writer(tmp, compress)
        state: dict[str, Any] = {}
        ind, store = pop.individuals, pop.genome
        n_gen = ind.n_generations

        # map: arrays always; the recipe when the map was made by a named constructor
        mp = pop.map
        for k in ("chrom", "pos_bp", "pos_cm", "chrom_cm"):
            w.add("map.npz", k, getattr(mp, k))
        d = mp.to_dict()
        state["map"] = {"unlinked": bool(mp.unlinked),
                        "recipe": None if d.get("kind") == "arrays" else d}
        if mp.interference_nu is not None and d.get("kind") == "arrays":
            state["map"]["interference_nu"] = mp.interference_nu   # written only when set
        if mp.sex_specific and d.get("kind") == "arrays":
            # sex-specific maps (written only when present, so other saves are unchanged)
            if mp.sex_ratio_fm is not None:
                state["map"]["sex_ratio_fm"] = mp.sex_ratio_fm
            else:
                for k in _SEX_MAP_ARRAYS:
                    w.add("map.npz", k, getattr(mp, k))
                state["map"]["sex_arrays"] = True

        # founders
        f = pop.founders
        if not as_recipe:
            w.add("founders.npz", "haplotypes", _pack_founders(f.haplotypes))
        w.add("founders.npz", "deme", f.deme)
        w.add("founders.npz", "freq", f.freq)
        for i, (name, a) in enumerate(f.attrs.items()):
            w.add("founders.npz", f"attr{i}", a)
        for i, (name, a) in enumerate(f.site_attrs.items()):
            w.add("founders.npz", f"site_attr{i}", a)
        if as_recipe and _ts_founders(pop):
            from ..founders.coalescent import copy_tree_sequences

            copy_tree_sequences(f, tmp / _TS_DIR)
        state["founders"] = {"n_sites": f.n_sites, "packed": bool(f.haplotypes.packed),
                             "form": "recipe" if as_recipe else "alleles",
                             "recipe": _founder_recipe(pop) if as_recipe else None,
                             "deme_names": list(f.deme_names), "attrs": list(f.attrs),
                             "site_attrs": list(f.site_attrs),
                             "spec": None if pop.founder_spec is None else pop.founder_spec.to_dict()}
        slot = getattr(pop, "_genome_slot", None)
        if slot is not None:                   # written only for founders that supply the map
            state["founders"]["genome_slot"] = slot.to_dict()

        # tables
        w.add("tables.npz", "generation_sizes", ind.generation_sizes)
        for col in ("sex", "mother", "father", "union", "deme"):
            w.add("tables.npz", f"individual_{col}", getattr(ind, col))
        attrs = ind.attrs
        for i, a in enumerate(attrs.values()):
            w.add("tables.npz", f"individual_attr{i}", a)
        un = pop.unions
        for col in ("mother", "father", "generation", "n_offspring", "round"):
            w.add("tables.npz", f"union_{col}", getattr(un, col))
        state["tables"] = {"n": ind.n, "n_generations": n_gen, "n_unions": un.n,
                           "attrs": list(attrs)}
        mh = getattr(pop, "mate_history", None)
        if mh is not None:                    # mate-pair spells (pop.mate_history)
            for col, a in mh.to_arrays().items():
                w.add("tables.npz", f"mate_history_{col}", a)
            state["tables"]["mate_history"] = int(mh.n)

        # genome store
        g_state: dict[str, Any] = {"kind": None, "records": [], "haplotypes": [], "origin": []}
        for g in range(1, n_gen):
            mu = store.mutations(g)
            if mu is not None:                 # de novo mutations (only at mutation rate > 0)
                g_state.setdefault("mutations", []).append(g)
                w.add("genome.npz", f"m{g}_offsets", mu.offsets)
                w.add("genome.npz", f"m{g}_sites", mu.sites)
            try:
                t = store.transmission(g)
            except ValueError:
                continue
            if genome_resolution(store) == "site":
                t = store._full_record(g)      # the kept strand bits (compact, same content)
            g_state["records"].append(g)
            if isinstance(t, Transmission):
                w.add("genome.npz", f"t{g}_start", t.start)
                w.add("genome.npz", f"t{g}_offsets", t.offsets)
                w.add("genome.npz", f"t{g}_switches", t.switches)
            else:
                w.add("genome.npz", f"t{g}_strand_bits", t.strand_bits)
        if isinstance(store, MosaicStore):
            g_state["kind"] = "mosaic"
            g_state["cached"] = list(store.cached_generations)
            g_state["options"] = {"mosaic_cache": store.mosaic_cache,
                                  "founder_block_bytes": store.founder_block_bytes,
                                  "resolution": store.resolution, "compose": store.compose}
            g_state["options"]["crossover_draw"] = store.crossover_draw   # the mode used
        elif isinstance(store, DenseStore):
            g_state["kind"] = "dense"
            g_state["options"] = {"keep_last": store.keep_last, "track_origin": store.track_origin}
            for g in range(n_gen):
                rows = ind.generation_slice(g)
                if not store.has_genotypes(rows):
                    continue
                g_state["haplotypes"].append(g)
                w.add("genome.npz", f"h{g}", np.packbits(store.haplotypes(rows), axis=-1))
                if store.track_origin:
                    w.add("genome.npz", f"o{g}", store.origin(rows))
        else:  # pragma: no cover - only two backends exist
            raise TypeError(f"cannot save a {type(store).__name__}")
        if store.n_generations != n_gen:
            raise RuntimeError("the genome store and the individual table disagree")
        state["genome"] = g_state

        # trait values
        vals = pop.values
        index = []
        for t in vals.traits():
            comps = list(vals.components(t)) + ([None] if vals.has(t, None) else [])
            for c in comps:
                w.add("values.npz", f"v{len(index)}", vals.get(t, c))
                index.append([t, c])
        state["values"] = index

        # realized architecture
        rs = pop.architecture.state()
        w.add("architecture.npz", "p0", rs["p0"])
        if rs["coords"] is not None:
            w.add("architecture.npz", "coords", rs["coords"])
        eff = []
        for i, (lab, (sites, b)) in enumerate(rs["effects"].items()):
            w.add("architecture.npz", f"e{i}_sites", sites)
            w.add("architecture.npz", f"e{i}_b", b)
            eff.append(lab)
        fields = []
        for i, (lab, feats) in enumerate(rs["fields"].items()):
            for name, a in feats.items():
                w.add("architecture.npz", f"f{i}_{name}", a)
            fields.append([lab, list(feats)])
        state["architecture"] = {"spec": rs["spec"].to_dict(), "has_coords": rs["coords"] is not None,
                                 "effects": eff, "fields": fields, "frozen": rs["frozen"],
                                 "diagnostics": rs["diagnostics"], "label_draws": rs["label_draws"]}

        # orchestrator state
        coords = private["coords"]
        for g, c in enumerate(coords):
            if c is not None:
                w.add("coords.npz", f"c{g}", c)
        state["population"] = {
            "seed": pop.seed, "storage": pop.storage,
            "storage_options": dict(pop.storage_options),
            "keep_genotypes": pop.keep_genotypes,
            "mating": pop.mating.to_dict(),
            "structure": None if pop.structure is None else pop.structure.to_dict(),
            "initial": private["initial"], "schedule": [dict(h) for h in pop.schedule],
            "added_traits": [dict(h) for h in pop.added_traits],
            "numbering": int(private["numbering"]), "pending_map": private["pending_map"],
            "deme_names": private["deme_names"],
            "coords": [c is not None for c in coords],
        }
        if pop._mutation_rate_spec() is not None:      # absent at rate 0: files as before
            state["population"]["mutation_rate"] = pop._mutation_rate_spec()
        diag = pop.architecture.diagnostics
        state["log_traits_alias"] = [g for g, e in enumerate(pop.log)
                                     if isinstance(e, dict) and g in diag and e.get("traits") is diag[g]]

        (tmp / "log.json").write_text(_json.dumps(pop.log, "pop.log"), encoding="utf-8")
        manifest = {
            "format": FORMAT, "format_version": FORMAT_VERSION,
            "popstatgensim": _version(), "numpy": np.__version__,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "seed": pop.seed, "n_generations": n_gen, "n_individuals": ind.n,
            "generation_sizes": ind.generation_sizes.tolist(), "n_sites": mp.n_sites,
            "storage": pop.storage, "genome_resolution": genome_resolution(store),
            "traits": list(pop.architecture.spec.trait_names),
            "spec": _spec_or_none(pop),
            "state": _json.encode(state, "state"),
            "arrays": w.write(),
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        _replace_dir(tmp, path, overwrite)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return path


def _version() -> str:
    from .. import __version__

    return __version__


# ---------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------

def read_population(path, *, verify: bool = True, lazy_founders: bool | None = None) -> dict:
    """Rebuild every component of a saved population (called by `Population.load`).

    Returns a dict with ``map``, ``founders``, ``founder_spec``, ``genome``, ``individuals``,
    ``unions``, ``values``, ``architecture``, ``log``, ``seed``, ``storage``,
    ``storage_options``, ``keep_genotypes``, ``mating``, ``structure``, ``schedule``, ``added_traits`` and
    ``private`` (the orchestrator's own bookkeeping: ``numbering``, ``pending_map`` (JSON),
    ``deme_names``, ``coords``, ``initial``).

    Founders saved as a recipe are regenerated (`FounderRecipeError` on an incompatible version
    or a mismatch); ``lazy_founders`` None follows the saved ``storage_options``, True/False
    forces on-demand or full drawing (same alleles either way).
    """
    from ..founders.base import Founders, FounderSpec
    from ..genome.founders import FounderHaplotypes
    from ..genome.map import GenomeMap
    from ..genome.store import DenseStore, MosaicStore, make_store
    from ..genome.mutation import Mutations
    from ..genome.transmission import Transmission, UnlinkedTransmission
    from ..mating.model import as_mating
    from ..population.individuals import Individuals, Unions
    from ..population.structure import Structure
    from ..traits.engine import RealizedArchitecture
    from ..traits.values import TraitValues

    root = Path(path)
    manifest = read_manifest(root)
    state = _json.decode(manifest["state"])
    r = _Reader(root, manifest["arrays"], verify)
    try:
        # map
        arrays = {k: r.get("map.npz", k) for k in ("chrom", "pos_bp", "pos_cm", "chrom_cm")}
        ms = state["map"]
        if ms["recipe"] is not None:
            mp = GenomeMap.from_dict(ms["recipe"])
            if not (mp.unlinked == ms["unlinked"]
                    and all(np.array_equal(getattr(mp, k), a) for k, a in arrays.items())):
                raise ValueError(f"{path}: the map's recipe {ms['recipe']} does not reproduce the "
                                 "saved map arrays (the GenomeMap constructors changed?)")
        else:
            sex = ({k: r.get("map.npz", k) for k in _SEX_MAP_ARRAYS}
                   if ms.get("sex_arrays") else {})
            mp = GenomeMap(arrays["chrom"], arrays["pos_bp"], arrays["pos_cm"], arrays["chrom_cm"],
                           unlinked=ms["unlinked"], sex_ratio_fm=ms.get("sex_ratio_fm"),
                           interference_nu=ms.get("interference_nu"), **sex)

        # founders
        fs = state["founders"]
        attrs = {name: r.get("founders.npz", f"attr{i}") for i, name in enumerate(fs["attrs"])}
        site_attrs = {name: r.get("founders.npz", f"site_attr{i}")
                      for i, name in enumerate(fs["site_attrs"])}
        if fs.get("form", "alleles") == "recipe":
            recipe = fs["recipe"]
            founders = _regenerate_founders(recipe, fs, mp, state["population"]["storage"],
                                            state["population"]["storage_options"],
                                            lazy_founders, path)
            _check_regenerated(founders, recipe, fs["deme_names"], r.get("founders.npz", "deme"),
                               r.get("founders.npz", "freq"), attrs, site_attrs, path)
            fh = founders.haplotypes
        else:
            bits = r.get("founders.npz", "haplotypes")
            if fs["packed"]:
                fh = FounderHaplotypes.from_packed(np.ascontiguousarray(bits), fs["n_sites"],
                                                   copy=False)
            else:
                fh = FounderHaplotypes(np.unpackbits(bits, axis=1, count=fs["n_sites"]),
                                       packed=False)
            founders = Founders(
                haplotypes=fh, deme=r.get("founders.npz", "deme"), deme_names=fs["deme_names"],
                freq=r.get("founders.npz", "freq"), attrs=attrs, site_attrs=site_attrs)
        founder_spec = None if fs["spec"] is None else FounderSpec.from_dict(fs["spec"])
        genome_slot = None
        if fs.get("genome_slot") is not None:
            from ..study.genome import GenomeSpec

            genome_slot = GenomeSpec.from_dict(fs["genome_slot"])

        # tables: one append per generation, every attribute given explicitly
        ts = state["tables"]
        sizes = r.get("tables.npz", "generation_sizes")
        cols = {c: r.get("tables.npz", f"individual_{c}")
                for c in ("sex", "mother", "father", "union", "deme")}
        attr_cols = {name: r.get("tables.npz", f"individual_attr{i}")
                     for i, name in enumerate(ts["attrs"])}
        ind = Individuals()
        start = 0
        for g, n in enumerate(sizes.tolist()):
            rows = slice(start, start + n)
            ind.append(sex=cols["sex"][rows], mother=cols["mother"][rows],
                       father=cols["father"][rows], union=cols["union"][rows],
                       deme=cols["deme"][rows], attrs={k: a[rows] for k, a in attr_cols.items()})
            start += n
        un = Unions()
        if ts["n_unions"]:
            un.append(**{c: r.get("tables.npz", f"union_{c}")
                         for c in ("mother", "father", "generation", "n_offspring", "round")})
        mate_history = None
        if ts.get("mate_history") is not None:
            from ..population.mate_history import MatePairHistory

            mate_history = MatePairHistory(**{c: r.get("tables.npz", f"mate_history_{c}")
                                              for c in ("female", "male", "formed", "separated")})

        # genome store
        ps = state["population"]
        gs = state["genome"]
        n_gen = len(sizes)
        records: list = [None] * n_gen
        for g in gs["records"]:
            if r.has("genome.npz", f"t{g}_strand_bits"):
                records[g] = UnlinkedTransmission(r.get("genome.npz", f"t{g}_strand_bits"))
            else:
                records[g] = Transmission(r.get("genome.npz", f"t{g}_start"),
                                          r.get("genome.npz", f"t{g}_offsets"),
                                          r.get("genome.npz", f"t{g}_switches"))
        mutations: list = [None] * n_gen
        for g in gs.get("mutations", []):
            mutations[g] = Mutations(r.get("genome.npz", f"m{g}_offsets"),
                                     r.get("genome.npz", f"m{g}_sites"))
        options = dict(gs["options"])          # the store's own (storage_options + retention)
        parents = [ind.parents_of(ind.generation_slice(g)) for g in range(n_gen)]
        if gs["kind"] == "mosaic":
            options.setdefault("resolution", "tick")   # saved before the option existed
            options.setdefault("crossover_draw", "stream")   # saved before keyed was the default
            store = make_store(mp, fh, "mosaic", **options)
            for g in range(1, n_gen):
                if records[g] is None:
                    raise ValueError(f"{path}: generation {g} has no transmission record")
                store.add_generation(np.ascontiguousarray(parents[g][:, 0]),
                                     np.ascontiguousarray(parents[g][:, 1]), None,
                                     transmission=records[g], mutations=mutations[g])
            store.retain(gs["cached"])
        else:
            m = fs["n_sites"]
            haps: list = [None] * n_gen
            origin: list | None = [None] * n_gen if options.get("track_origin") else None
            for g in gs["haplotypes"]:
                haps[g] = np.unpackbits(r.get("genome.npz", f"h{g}"), axis=-1, count=m)
                if origin is not None:
                    origin[g] = r.get("genome.npz", f"o{g}")
            store = DenseStore.from_arrays(mp, fh, [p[:, 0] for p in parents],
                                           [p[:, 1] for p in parents], haps, records, origin,
                                           mutations=mutations,
                                           **options)

        # values
        values = TraitValues(ind)
        everyone = slice(0, ind.n)
        for i, (t, c) in enumerate(state["values"]):
            values.set_generation(t, c, everyone, r.get("values.npz", f"v{i}"))

        # realized architecture
        a_s = state["architecture"]
        effects = {lab: (r.get("architecture.npz", f"e{i}_sites"), r.get("architecture.npz", f"e{i}_b"))
                   for i, lab in enumerate(a_s["effects"])}
        fields = {lab: {k: r.get("architecture.npz", f"f{i}_{k}") for k in keys}
                  for i, (lab, keys) in enumerate(a_s["fields"])}
        arch = RealizedArchitecture.from_state({
            "spec": a_s["spec"], "p0": r.get("architecture.npz", "p0"),
            "coords": r.get("architecture.npz", "coords") if a_s["has_coords"] else None,
            "effects": effects, "fields": fields, "frozen": a_s["frozen"],
            "diagnostics": a_s["diagnostics"], "label_draws": a_s["label_draws"]})

        coords = [r.get("coords.npz", f"c{g}") if has else None
                  for g, has in enumerate(ps["coords"])]
    finally:
        r.close()

    log = _json.loads((root / "log.json").read_text(encoding="utf-8"))
    for g in state.get("log_traits_alias", []):
        log[g]["traits"] = arch.diagnostics[g]

    so = dict(ps["storage_options"])
    if isinstance(store, MosaicStore):
        so.setdefault("crossover_draw", store.crossover_draw)   # the mode actually in use
    return {
        "map": mp, "founders": founders, "founder_spec": founder_spec, "genome": store,
        "genome_slot": genome_slot,
        "individuals": ind, "unions": un, "values": values, "architecture": arch, "log": log,
        "seed": ps["seed"], "storage": ps["storage"], "storage_options": so,
        "keep_genotypes": ps["keep_genotypes"],
        "mutation_rate": ps.get("mutation_rate"),       # absent: saved before mutation existed
        "mating": as_mating(ps["mating"], record=True),
        "mate_history": mate_history,
        "structure": None if ps["structure"] is None else Structure.from_dict(ps["structure"]),
        "schedule": ps["schedule"], "added_traits": ps["added_traits"],
        "private": {"numbering": ps["numbering"], "pending_map": ps["pending_map"],
                    "deme_names": ps["deme_names"], "coords": coords,
                    "initial": ps["initial"]},
    }
