"""Saving and loading a `Population` as explicit arrays and JSON (design sections 3 and 9).

A saved population is a directory::

    <path>/
      manifest.json       format, versions, the population's spec, every piece of JSON state,
                          and the dtype, shape and SHA-256 of every array
      log.json            pop.log (per-generation diagnostics, recorder outputs, timing)
      map.npz             chrom, pos_bp, pos_cm, chrom_cm (and, for sex-specific maps given
                          as arrays, pos_cm_female, pos_cm_male, chrom_cm_female, chrom_cm_male)
      founders.npz        haplotypes (bit-packed along sites), deme, freq, founder and site
                          attribute columns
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

__all__ = ["FORMAT", "FORMAT_VERSION", "save_population", "load_population", "write_population",
           "read_population", "read_manifest"]

FORMAT = "popstatgensim.population"
FORMAT_VERSION = 2

#: Rows of founder haplotypes packed per chunk (bounds the unpacked temporary).
_PACK_BYTES = 2**26
_SEX_MAP_ARRAYS = ("pos_cm_female", "pos_cm_male", "chrom_cm_female", "chrom_cm_male")


# ---------------------------------------------------------------------------------------------
# public entry points (thin wrappers of the Population methods)
# ---------------------------------------------------------------------------------------------

def save_population(pop, path, *, overwrite: bool = False, compress: bool = False) -> Path:
    """Save ``pop`` to the directory ``path``; same as ``pop.save(path)``."""
    return pop.save(path, overwrite=overwrite, compress=compress)


def load_population(path, *, verify: bool = True):
    """Load a population saved by `save_population`; same as ``Population.load(path)``."""
    from ..simulation.population import Population

    return Population.load(path, verify=verify)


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
                     compress: bool = False) -> Path:
    """Write ``pop`` to the directory ``path`` (called by `Population.save`).

    ``private`` carries the orchestrator's own bookkeeping that has no public accessor
    (``numbering``, ``pending_map``, ``deme_names``, ``coords``, ``initial``).
    """
    from ..genome.store import DenseStore, MosaicStore, genome_resolution
    from ..genome.transmission import Transmission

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
        w.add("founders.npz", "haplotypes", _pack_founders(f.haplotypes))
        w.add("founders.npz", "deme", f.deme)
        w.add("founders.npz", "freq", f.freq)
        for i, (name, a) in enumerate(f.attrs.items()):
            w.add("founders.npz", f"attr{i}", a)
        for i, (name, a) in enumerate(f.site_attrs.items()):
            w.add("founders.npz", f"site_attr{i}", a)
        state["founders"] = {"n_sites": f.n_sites, "packed": bool(f.haplotypes.packed),
                             "deme_names": list(f.deme_names), "attrs": list(f.attrs),
                             "site_attrs": list(f.site_attrs),
                             "spec": None if pop.founder_spec is None else pop.founder_spec.to_dict()}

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
                t = store._records[g]          # the kept strand bits (compact, same content)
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

def read_population(path, *, verify: bool = True) -> dict:
    """Rebuild every component of a saved population (called by `Population.load`).

    Returns a dict with ``map``, ``founders``, ``founder_spec``, ``genome``, ``individuals``,
    ``unions``, ``values``, ``architecture``, ``log``, ``seed``, ``storage``,
    ``storage_options``, ``keep_genotypes``, ``mating``, ``structure``, ``schedule``, ``added_traits`` and
    ``private`` (the orchestrator's own bookkeeping: ``numbering``, ``pending_map`` (JSON),
    ``deme_names``, ``coords``, ``initial``).
    """
    from ..founders.base import Founders, FounderSpec
    from ..genome.founders import FounderHaplotypes
    from ..genome.map import GenomeMap
    from ..genome.store import DenseStore, make_store
    from ..genome.mutation import Mutations
    from ..genome.transmission import Transmission, UnlinkedTransmission
    from ..mating.model import Mating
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
        bits = r.get("founders.npz", "haplotypes")
        if fs["packed"]:
            fh = FounderHaplotypes.from_packed(np.ascontiguousarray(bits), fs["n_sites"], copy=False)
        else:
            fh = FounderHaplotypes(np.unpackbits(bits, axis=1, count=fs["n_sites"]), packed=False)
        founders = Founders(
            haplotypes=fh, deme=r.get("founders.npz", "deme"), deme_names=fs["deme_names"],
            freq=r.get("founders.npz", "freq"),
            attrs={name: r.get("founders.npz", f"attr{i}") for i, name in enumerate(fs["attrs"])},
            site_attrs={name: r.get("founders.npz", f"site_attr{i}")
                        for i, name in enumerate(fs["site_attrs"])})
        founder_spec = None if fs["spec"] is None else FounderSpec.from_dict(fs["spec"])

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

    return {
        "map": mp, "founders": founders, "founder_spec": founder_spec, "genome": store,
        "individuals": ind, "unions": un, "values": values, "architecture": arch, "log": log,
        "seed": ps["seed"], "storage": ps["storage"], "storage_options": ps["storage_options"],
        "keep_genotypes": ps["keep_genotypes"],
        "mutation_rate": ps.get("mutation_rate"),       # absent: saved before mutation existed
        "mating": Mating.from_dict(ps["mating"]),
        "structure": None if ps["structure"] is None else Structure.from_dict(ps["structure"]),
        "schedule": ps["schedule"], "added_traits": ps["added_traits"],
        "private": {"numbering": ps["numbering"], "pending_map": ps["pending_map"],
                    "deme_names": ps["deme_names"], "coords": coords,
                    "initial": ps["initial"]},
    }
