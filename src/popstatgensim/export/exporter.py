"""`export_cohort`: write a simulated cohort as a release-like tree plus a truth sidecar.

::

    <root>/              only what the layout's outputs write, in its naming; nothing that is
                         not in a real release (no global indices, no simulated effects)
    <truth_root>/        (default "<root>.truth", outside <root>)
      export.json        layout, seed, package version, counts, and every file written (both
                         trees) with its writer, kind, size and SHA-256
      samples.tsv        FID IID withdrawn global_index generation sex sex_written
      variants.tsv       ID CHROM POS REF ALT site cm missing_rate (ALT = the simulator's "A")
      ...                truth tables of truth writers and of `ExportContext.add_truth`
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..genome.store import genome_resolution
from .coding import SexCoding, sex_coding
from .ascertainment import member_stage_names, write_ascertainment
from .context import ExportContext
from .layout import Layout
from .writers import WriterInfo, resolve_writer

__all__ = ["export_cohort", "ExportResult", "MANIFEST_FORMAT", "MANIFEST_VERSION"]

MANIFEST_FORMAT = "popstatgensim.export"
MANIFEST_VERSION = 1


@dataclass(frozen=True)
class ExportResult:
    """What `export_cohort` wrote.

    Attributes
    ----------
    root, truth_root : Path
        The release-like tree and the truth sidecar.
    files : list of Path
        Files of the release-like tree, in the order written.
    truth_files : list of Path
        Files of the truth sidecar (``export.json`` last).
    manifest : dict
        The content of ``export.json``.
    """

    root: Path
    truth_root: Path
    files: list
    truth_files: list
    manifest: dict


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _coding_for(info: WriterInfo, out) -> SexCoding | None:
    given = out.coding
    if info.sex is None:
        if given is not None:
            raise ValueError(f"output {out.path!r}: writer {info.name!r} writes no sex, but "
                             f"sex_coding={given.name!r} is set")
        return None
    if info.sex == "configurable":
        return given
    fixed = sex_coding(info.sex)
    if given is not None and given != fixed:
        raise ValueError(f"output {out.path!r}: the {info.name!r} format fixes the sex coding "
                         f"{fixed.name!r}; got {given.name!r}")
    return fixed


def _prepare(path: Path, overwrite: bool, what: str) -> None:
    if path.exists():
        if not overwrite and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"{what} {path} exists and is not empty (overwrite=True "
                                  f"replaces it)")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def _truth_tables(ctx: ExportContext, person: bool = False) -> None:
    s, v = ctx.samples, ctx.variants
    extra = {}
    if person:
        names = member_stage_names(ctx.cohort)
        if names is not None:
            extra["ascertained_by"] = names
    ctx.add_truth("samples.tsv", {
        "FID": s.fid, "IID": s.iid, "withdrawn": s.withdrawn, "global_index": s.idx,
        "generation": np.asarray(ctx.cohort.attr("generation")).astype(np.int64),
        "sex": np.asarray(ctx.cohort.attr("sex")).astype(np.int64),
        "sex_written": s.sex.astype(np.int64), **extra})
    ctx.add_truth("variants.tsv", {
        "ID": v.id, "CHROM": v.label, "POS": v.pos, "REF": v.ref, "ALT": v.alt,
        "site": v.sites, "cm": v.cm, "missing_rate": v.missing_rate})


def export_cohort(cohort, root, layout, *, seed: int, sites=None, truth_root=None,
                  overwrite: bool = False, person: bool = False) -> ExportResult:
    """Write ``cohort`` in the files and conventions of ``layout``.

    Parameters
    ----------
    cohort : Cohort
        The samples to export (with genotypes).
    root : path
        The release-like tree (created; must not exist or be empty unless ``overwrite``).
    layout : Layout, dict or str
        The target layout (`Layout.from_dict` for a dict; a preset name such as ``"ukb_like"``
        for that preset's defaults, see `popstatgensim.export.presets`).
    seed : int
        Seed of every draw of the export: ids, alleles, variant ids, missingness, birth years.
        The same cohort, layout and seed give byte-identical files (``export.json`` differs
        only in its ``created`` time).
    sites : optional
        Global site indices to export (default all).
    truth_root : path, optional
        The truth sidecar (default ``<root>.truth``); must be outside ``root``.
    overwrite : bool
        Replace existing ``root`` and ``truth_root``.
    person : bool
        A cohort drawn by an ascertainment design has its record written to the truth sidecar
        (``ascertainment.json`` and the card ``ascertainment.md``: counts only,
        `export.ascertainment`). ``person=True`` also adds the column ``ascertained_by`` (the
        stage that included the sample) to the truth ``samples.tsv``, when the cohort's members
        are those of the draw.

    Returns
    -------
    ExportResult
    """
    from .presets import PRESETS, preset

    if isinstance(layout, str):
        layout = preset(layout)
    layout = layout if isinstance(layout, Layout) else Layout.from_dict(layout)
    root = Path(os.fspath(root)).absolute()
    truth_root = (Path(os.fspath(truth_root)) if truth_root is not None
                  else root.with_name(root.name + ".truth")).absolute()
    if truth_root == root or root in truth_root.parents or truth_root in root.parents:
        raise ValueError("truth_root must be outside the export root (and not contain it)")
    plan = []
    for out in layout.outputs:
        func = resolve_writer(out.writer)
        info = func.writer_info
        if "{chrom}" in out.path and not info.chromosome:
            raise ValueError(f"output {out.path!r}: writer {info.name!r} does not write per "
                             f"chromosome")
        plan.append((out, func, info, _coding_for(info, out)))
    _prepare(root, overwrite, "export root")
    _prepare(truth_root, overwrite, "truth root")
    ctx = ExportContext(cohort, layout, root, truth_root, seed, sites)
    records = []
    for out, func, info, coding in plan:
        chroms = ctx.chromosomes() if "{chrom}" in out.path else [None]
        for c in chroms:
            path = ctx.path(out.path, c, truth=info.truth)
            path.parent.mkdir(parents=True, exist_ok=True)
            written = func(ctx, path, chrom=c, sex_coding=coding, **dict(out.options))
            for p in written:
                records.append({"path": Path(p), "writer": info.name, "kind": info.kind,
                                "truth": info.truth, "chrom": c,
                                "sex_coding": None if coding is None else coding.name})
    _truth_tables(ctx, person)
    ctx.truth_files += write_ascertainment(cohort, truth_root)
    records += [{"path": p, "writer": "truth", "kind": "other", "truth": True, "chrom": None,
                 "sex_coding": None} for p in ctx.truth_files]
    from .. import __version__

    files = []
    for r in records:
        p = Path(r["path"])
        base = truth_root if r["truth"] else root
        files.append({**r, "path": p.relative_to(base).as_posix(), "bytes": p.stat().st_size,
                      "sha256": _sha256(p)})
    manifest = {
        "format": MANIFEST_FORMAT, "version": MANIFEST_VERSION,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "popstatgensim": __version__, "seed": ctx.seed, "layout": layout.to_dict(),
        "n_samples": ctx.n, "n_withdrawn": int(ctx.samples.withdrawn.sum()),
        "n_variants": ctx.m, "chromosomes": ctx.chromosomes(),
        "generations": sorted(set(np.asarray(cohort.attr("generation")).tolist())),
        "genome_resolution": genome_resolution(cohort.pop.genome),
        "files": files,
    }
    if layout.name in PRESETS:      # which conventions are public, from h2est, or placeholders
        manifest["conventions"] = [c.to_dict() for c in PRESETS[layout.name].conventions]
    if layout.phase_errors.active:
        manifest["phase_errors"] = {**layout.phase_errors.to_dict(),
                                    "streams": ["phase_switch", "phase_flip"],
                                    "realized": dict(ctx.phase_stats)}
    mpath = truth_root / "export.json"
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    return ExportResult(root=root, truth_root=truth_root,
                        files=[r["path"] for r in records if not r["truth"]],
                        truth_files=[r["path"] for r in records if r["truth"]] + [mpath],
                        manifest=manifest)

