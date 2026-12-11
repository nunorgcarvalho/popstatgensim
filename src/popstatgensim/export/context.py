"""`ExportContext`: what every writer of one export sees.

The context is built once per export and is the only source of ids, sexes, variant names,
alleles, missingness and randomness, so all files of an export agree with each other (the
``.bed`` and the ``.pgen`` have the same missing calls; the phenotype table names the same
samples as the ``.fam``; a KING table uses the same ids and chromosome labels).
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from ..core.rng import Streams
from .layout import Layout
from .samples import SampleIds, birth_years, make_sample_ids
from .tables import write_delimited
from .variants import VariantInfo, chrom_label, make_variants

__all__ = ["ExportContext", "MISSING_DOSAGE"]

#: Missing call in the int8 dosage blocks of `ExportContext.genotype_blocks` (pgenlib's code).
MISSING_DOSAGE = -9

#: Sites per chunk of the missing-call mask: the mask of a site depends only on the seed, the
#: site's chunk and the sample count, never on the block size a writer streams with.
_MASK_CHUNK = 256


class ExportContext:
    """The state shared by the writers of one export (see `popstatgensim.export.writers`).

    Parameters
    ----------
    cohort : Cohort
        The cohort to export (rows of every per-sample file, in cohort order).
    layout : Layout
        The target layout.
    root, truth_root : path
        The release-like tree and the truth sidecar (outside ``root``).
    seed : int
        Seed of every random draw of the export (ids, alleles, missingness, ...).
    sites : optional
        Global site indices to export (default all).

    Attributes
    ----------
    samples : SampleIds
        Exported ids, withdrawn flags and sexes.
    variants : VariantInfo
        Exported variant ids, labels, alleles and missing-call rates.
    view : GenotypeView
        The cohort's genotypes at the exported sites (dosages of ALT).
    """

    def __init__(self, cohort, layout: Layout, root, truth_root, seed: int, sites=None) -> None:
        self.cohort = cohort
        self.layout = layout
        self.root = Path(os.fspath(root))
        self.truth_root = Path(os.fspath(truth_root))
        self.streams = Streams(seed)
        self.seed = self.streams.seed
        self.view = cohort.view(None if sites is None else np.asarray(sites, dtype=np.int64))
        self.samples: SampleIds = make_sample_ids(cohort, layout.ids, self.streams,
                                                  layout.missingness.sex_unknown)
        self.variants: VariantInfo = make_variants(self.view, layout.variants,
                                                   layout.missingness, self.streams)
        order = np.argsort(self.samples.idx, kind="stable")
        self._sorted_idx, self._sorted_pos = self.samples.idx[order], order
        self._cache: dict = {}
        self.truth_files: list[Path] = []

    # -- randomness ---------------------------------------------------------------------------

    def rng(self, name: str, *key: int) -> np.random.Generator:
        """A generator of the export's named stream ``name`` (see `core.rng.Streams`). Writers
        use their own names (e.g. ``"king.ibs0"``) so they never share draws."""
        return self.streams.get(name, *key)

    # -- samples ------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        return self.samples.n

    def positions(self, idx) -> np.ndarray:
        """Rows (in the genotype files) of global indices ``idx``; raises if any is not
        exported."""
        idx = np.asarray(idx, dtype=np.int64)
        k = np.searchsorted(self._sorted_idx, idx)
        k = np.minimum(k, max(self._sorted_idx.size - 1, 0))
        ok = self._sorted_idx.size > 0 and (self._sorted_idx[k] == idx)
        if not np.all(ok):
            raise KeyError("some individuals are not in the export")
        return self._sorted_pos[k]

    def exported(self, idx) -> np.ndarray:
        """(len(idx),) bool: which global indices are exported."""
        idx = np.asarray(idx, dtype=np.int64)
        if self._sorted_idx.size == 0:
            return np.zeros(idx.shape, dtype=bool)
        k = np.minimum(np.searchsorted(self._sorted_idx, idx), self._sorted_idx.size - 1)
        return self._sorted_idx[k] == idx

    def parent_ids(self, which: str, missing: str | None = None,
                   rows: np.ndarray | None = None) -> np.ndarray:
        """(n,) str IID of each sample's ``"father"`` or ``"mother"``, or ``missing`` (default
        the layout's parent code) when that parent is not exported, or is withdrawn and
        ``rows`` (a mask of the rows being written) excludes it."""
        if which not in ("father", "mother"):
            raise ValueError(f"which must be 'father' or 'mother', got {which!r}")
        missing = self.layout.missing.parent if missing is None else missing
        par = self.cohort.pop.individuals.parents_of(self.samples.idx)[:, 0 if which == "mother" else 1]
        out = np.full(self.n, missing, dtype=object)
        has = (par >= 0) & self.exported(par)
        pos = self.positions(par[has])
        keep = np.ones(pos.size, dtype=bool) if rows is None else np.asarray(rows)[pos]
        sel = np.flatnonzero(has)[keep]
        out[sel] = self.samples.iid[pos[keep]]
        return out.astype(str) if out.size else np.zeros(0, dtype=str)

    @property
    def birth_years(self) -> np.ndarray:
        """(n,) int64 years of birth: ``floor`` of the population's ``"birth_year"`` attribute
        when it was drawn (`population.assign_birth_years`) for every exported sample, else
        the export's own synthetic years (`samples.birth_years`, stream ``"birth"``)."""
        if "birth" not in self._cache:
            attrs = self.cohort.pop.individuals.attrs
            drawn = np.asarray(attrs["birth_year"])[self.samples.idx] \
                if "birth_year" in attrs else None
            if drawn is not None and np.isfinite(drawn).all():
                self._cache["birth"] = np.floor(drawn).astype(np.int64)
            else:
                self._cache["birth"] = birth_years(self.cohort.pop, self.samples.idx,
                                                   self.rng("birth"), self.layout.birth_years)
        return self._cache["birth"]

    def pcs(self, k: int) -> np.ndarray:
        """(n, k) leading genotype principal-component scores of the cohort (cached)."""
        key = ("pcs", int(k))
        if key not in self._cache:
            self._cache[key] = np.asarray(self.cohort.pca(int(k)).scores)[:, :k]
        return self._cache[key]

    # -- variants and genotypes ---------------------------------------------------------------

    @property
    def m(self) -> int:
        return self.variants.m

    def chromosomes(self) -> list[int]:
        """Chromosome codes of the exported variants."""
        return self.variants.chromosomes()

    def chrom_label(self, code: int) -> str:
        """Label of chromosome ``code`` in the layout's style."""
        return chrom_label(int(code), self.layout.variants.chrom_style)

    def missing_mask(self, a: int, b: int) -> np.ndarray:
        """(n, b - a) bool missing calls at exported-variant positions ``a:b``."""
        n = self.n
        rate = self.variants.missing_rate
        out = np.zeros((n, b - a), dtype=bool)
        if not rate[a:b].any():
            return out
        for c in range(a // _MASK_CHUNK, (b - 1) // _MASK_CHUNK + 1):
            lo, hi = c * _MASK_CHUNK, min((c + 1) * _MASK_CHUNK, self.m)
            r = rate[lo:hi]
            if not r.any():
                continue
            u = self.rng("missing_calls", c).random((n, hi - lo))
            s, e = max(lo, a), min(hi, b)
            out[:, s - a:e - a] = u[:, s - lo:e - lo] < r[s - lo:e - lo]
        return out

    def genotype_blocks(self, sl: slice | None = None, block_size: int | None = None
                        ) -> Iterator[tuple[slice, np.ndarray]]:
        """Iterate over the exported genotypes in blocks of consecutive variants.

        Yields ``(slice, (n, w) int8)``: positions in the exported variants and the ALT dosages
        with missing calls set to `MISSING_DOSAGE`. ``sl`` restricts to a range (e.g.
        ``ctx.variants.slice_of(chrom)``).
        """
        sl = slice(0, self.m) if sl is None else sl
        sub = self.view.subset(sites=sl)
        for part, x in sub.blocks(block_size, standardize=False, dtype=np.uint8):
            a, b = sl.start + part.start, sl.start + part.stop
            g = x.astype(np.int8)
            g[self.missing_mask(a, b)] = MISSING_DOSAGE
            yield slice(a, b), g

    def haplotype_blocks(self, sl: slice | None = None, block_size: int | None = None
                         ) -> Iterator[tuple[slice, np.ndarray]]:
        """Like `genotype_blocks`, but yields ``(slice, (n, 2, w) int8)`` ALT alleles per
        haplotype (``[:, 0]`` maternal, ``[:, 1]`` paternal) with the missing calls of
        `genotype_blocks` (the same mask, both haplotypes) set to `MISSING_DOSAGE`."""
        sl = slice(0, self.m) if sl is None else sl
        sub = self.view.subset(sites=sl)
        w = block_size or max(1, min(4096, 2_000_000 // max(self.n, 1)))
        for a in range(0, sub.m, w):
            b = min(sub.m, a + w)
            h = sub.reader.haplotypes(slice(sub.sites[a], sub.sites[b - 1] + 1)
                                      if int(sub.sites[b - 1]) - int(sub.sites[a]) == b - a - 1
                                      else sub.sites[a:b]).astype(np.int8)
            h[np.broadcast_to(self.missing_mask(sl.start + a, sl.start + b)[:, None, :],
                              h.shape)] = MISSING_DOSAGE
            yield slice(sl.start + a, sl.start + b), h

    # -- files --------------------------------------------------------------------------------

    def path(self, template: str, chrom: int | None = None, *, truth: bool = False) -> Path:
        """Expand an output path template (``{chrom}`` -> chromosome label) under the export
        root, or the truth root."""
        if ("{chrom}" in template) != (chrom is not None):
            raise ValueError(f"path {template!r}: '{{chrom}}' is expanded per chromosome only")
        rel = template.replace("{chrom}", self.chrom_label(chrom)) if chrom is not None \
            else template
        return (self.truth_root if truth else self.root) / rel

    def add_truth(self, name: str, columns: Mapping[str, np.ndarray], **fmt) -> Path:
        """Write a truth table ``name`` (relative path) into the truth sidecar, tab separated
        with header and ``NA`` (override with `write_delimited` keywords); the exporter records
        it in the manifest."""
        p = write_delimited(self.truth_root / name, columns, **fmt)
        self.truth_files.append(p)
        return p
