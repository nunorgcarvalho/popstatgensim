"""The writer interface every exporter module plugs into.

A **writer** is a function decorated with `writer`::

    @writer("plink1", kind="genotypes", sex="plink", chromosome=True)
    def write_plink1(ctx, path, *, chrom=None, sex_coding=None, **options) -> list[Path]:
        ...

It is called by `export_cohort` once per `Output` that names it (once per chromosome when the
output's path contains ``{chrom}``) with

* ``ctx`` -- the `ExportContext`: the cohort, the layout, the exported sample ids, sexes and
  birth years, the variant table (ids, labels, alleles, missing rates), missingness-applied
  genotype blocks, named random streams, and the pair and segment helpers of
  `popstatgensim.export.tables`;
* ``path`` -- the output's expanded path (under the export root, or under the truth root for a
  truth writer); multi-file writers append their extensions;
* ``chrom`` -- the chromosome code (map index + 1) for a per-chromosome call, else None;
* ``sex_coding`` -- the resolved `SexCoding` (see below);
* the output's ``options``.

It returns the paths it wrote; the exporter records them (size, SHA-256, writer, kind) in the
manifest. Writers draw randomness only from ``ctx.rng(<name>, ...)`` so an export is a pure
function of the cohort, the layout and the seed, and they never write ids other than the
context's.

**Kinds** (`KINDS`) say what a writer's rows are: ``"genotypes"``, ``"samples"`` (one row per
sample: phenotypes, covariates, sample lists, pedigrees), ``"variants"``, ``"pairs"`` (one row per
sample pair, e.g. a KING ``.kin0``), ``"segments"`` (one row per shared segment of a pair, e.g. a
KING ``.seg``) or ``"other"``.

**Sex** (``sex=`` of `writer`): None -- the files carry no sex and an output that sets
``sex_coding`` is rejected; ``"configurable"`` -- the output chooses the coding and the writer
must raise if it writes sex and none was set; a coding name (``"plink"``) -- the format fixes
the coding, which the writer always receives, and an output naming another coding is rejected.

**Truth writers** (``truth=True``) write into the truth sidecar, a directory outside the export
root, so the release-like tree can be copied without any simulation truth.

**Discovery.** Built-in writers are listed in `BUILTIN` (name -> ``"module:function"``) and
imported only when an output uses them; a new module inside ``popstatgensim.export`` adds its
entries there. An output may also name any ``"package.module:function"`` directly.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # pragma: no cover
    from .coding import SexCoding
    from .context import ExportContext

__all__ = ["KINDS", "BUILTIN", "Writer", "WriterInfo", "writer", "resolve_writer"]

KINDS = ("genotypes", "samples", "variants", "pairs", "segments", "other")

#: Built-in writer names -> ``"module:function"`` (modules relative to ``popstatgensim.export``).
BUILTIN: dict[str, str] = {
    "plink1": ".plink:write_plink1",
    "plink2": ".plink:write_plink2",
    "table": ".sample_files:write_table",
    "pedigree": ".sample_files:write_pedigree",
    "sample_list": ".sample_files:write_sample_list",
    "king.kin0": ".king:write_kin0",
    "king.seg": ".king:write_seg",
    "king.segments": ".king:write_segments",
    "hapibd.ibd": ".ibd:write_hapibd",
    "ibd.segments": ".ibd:write_segment_table",
    "relatives.truth": ".relatives:write_truth",
    "ukb.rel": ".biobank:write_ukb_rel",
    "aou.relatedness": ".biobank:write_aou_relatedness",
    "omop.measurement": ".biobank:write_omop_measurement",
}


class Writer(Protocol):
    """The call signature of a writer (see the module notes)."""

    writer_info: "WriterInfo"

    def __call__(self, ctx: "ExportContext", path: Path, *, chrom: int | None = None,
                 sex_coding: "SexCoding | None" = None, **options) -> list[Path]: ...


@dataclass(frozen=True)
class WriterInfo:
    """What the exporter needs to know about a writer (set by `writer`)."""

    name: str
    kind: str
    sex: str | None = None
    chromosome: bool = False
    truth: bool = False


def writer(name: str, *, kind: str, sex: str | None = None, chromosome: bool = False,
           truth: bool = False) -> Callable[[Callable], Callable]:
    """Decorator marking a function as a writer (attaches a `WriterInfo`; no registration).

    Parameters
    ----------
    name : str
        The writer's name (its key in `BUILTIN`, if built in).
    kind : str
        One of `KINDS`.
    sex : None, "configurable" or a coding name
        See the module notes.
    chromosome : bool
        Whether the writer accepts ``{chrom}`` in its path (one call per chromosome).
    truth : bool
        Whether its files go to the truth sidecar.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if sex is not None and sex != "configurable":
        from .coding import sex_coding

        sex_coding(sex)

    def deco(func: Callable) -> Callable:
        func.writer_info = WriterInfo(name=name, kind=kind, sex=sex, chromosome=chromosome,
                                      truth=truth)
        return func

    return deco


def resolve_writer(ref: str) -> Writer:
    """The writer function named by ``ref`` (a `BUILTIN` name or ``"module:function"``)."""
    target = BUILTIN.get(ref, ref)
    if ":" not in target:
        raise KeyError(f"no writer {ref!r}; built-in writers: {sorted(BUILTIN)} "
                       f"(or give 'package.module:function')")
    mod, _, fn = target.partition(":")
    if mod.startswith("."):
        module = importlib.import_module(mod, __package__)
    else:
        module = importlib.import_module(mod)
    func = getattr(module, fn, None)
    if func is None or not hasattr(func, "writer_info"):
        raise TypeError(f"{target} is not a writer (decorate it with "
                        f"popstatgensim.export.writer)")
    return func
