"""Exported variant identities: chromosome labels, ids, REF/ALT letters and missing-call rates.

The simulator's allele ``"A"`` (the one its dosages count) is always written as ALT; the letters
are drawn per site, so they carry no information about the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layout import Missingness, VariantScheme

__all__ = ["VariantInfo", "make_variants", "chrom_label"]

_BASES = "ACGT"
_PAIRS = [(r, a) for r in _BASES for a in _BASES if r != a]
_AMBIGUOUS = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


def chrom_label(code: int, style: str) -> str:
    """The label of chromosome ``code`` (map index + 1) in ``style`` (``"number"``/``"chr"``)."""
    return f"chr{code}" if style == "chr" else str(code)


@dataclass(frozen=True)
class VariantInfo:
    """The exported identity of every exported site, in genome order.

    Attributes
    ----------
    sites : (m,) int64
        Global site indices (simulation truth).
    chrom : (m,) int64
        Chromosome codes (map index + 1).
    label : (m,) str
        Chromosome labels as written (``1`` or ``chr1``).
    pos : (m,) int64
        Base-pair positions.
    cm : (m,) float64
        Map positions in cM from the chromosome start.
    ref, alt : (m,) str
        Allele letters; ALT is the simulator's counted allele ``"A"``.
    id : (m,) str
        Variant ids, unique.
    missing_rate : (m,) float64
        The missing-call probability of each variant.
    """

    sites: np.ndarray
    chrom: np.ndarray
    label: np.ndarray
    pos: np.ndarray
    cm: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    id: np.ndarray
    missing_rate: np.ndarray

    @property
    def m(self) -> int:
        return int(self.sites.size)

    def chromosomes(self) -> list[int]:
        """The chromosome codes present, in order."""
        return np.unique(self.chrom).tolist()

    def slice_of(self, chrom: int) -> slice:
        """Positions (in the exported variants) of chromosome ``chrom``."""
        a = int(np.searchsorted(self.chrom, chrom, side="left"))
        b = int(np.searchsorted(self.chrom, chrom, side="right"))
        if a == b:
            raise KeyError(f"no exported variant on chromosome {chrom}")
        return slice(a, b)

    def span(self, chrom, start_bp, end_bp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First and last exported variant positions within ``[start_bp, end_bp]`` on
        ``chrom``, and the variant count (vectorized; -1, -1, 0 where none falls inside)."""
        chrom = np.atleast_1d(np.asarray(chrom, dtype=np.int64))
        start = np.atleast_1d(np.asarray(start_bp, dtype=np.int64))
        end = np.atleast_1d(np.asarray(end_bp, dtype=np.int64))
        key = self.chrom * (np.int64(1) << 40) + self.pos
        lo = np.searchsorted(key, chrom * (np.int64(1) << 40) + start, side="left")
        hi = np.searchsorted(key, chrom * (np.int64(1) << 40) + end, side="right")
        count = hi - lo
        first = np.where(count > 0, lo, -1)
        last = np.where(count > 0, hi - 1, -1)
        return first, last, count


def _ids(scheme: VariantScheme, label, pos, ref, alt, rng) -> np.ndarray:
    m = pos.size
    if scheme.id_style == "rsid":
        nums = 1000 + rng.choice(max(100 * m, 10**7), size=m, replace=False)
        return np.array([f"rs{v}" for v in nums.tolist()], dtype=str)
    if scheme.id_style == "chr:pos":
        parts = zip(label.tolist(), pos.tolist())
        out = [f"{c}:{p}" for c, p in parts]
    elif scheme.id_style == "chr:pos:ref:alt":
        out = [f"{c}:{p}:{r}:{a}" for c, p, r, a in
               zip(label.tolist(), pos.tolist(), ref.tolist(), alt.tolist())]
    else:
        out = [f"{c}_{p}_{r}_{a}" for c, p, r, a in
               zip(label.tolist(), pos.tolist(), ref.tolist(), alt.tolist())]
    return np.array(out, dtype=str)


def make_variants(view, scheme: VariantScheme, missingness: Missingness, streams) -> VariantInfo:
    """The `VariantInfo` of ``view``'s sites (streams ``"alleles"``, ``"variant_ids"``,
    ``"missing_rates"`` of ``streams``)."""
    mp = view.store.map
    s = np.asarray(view.sites, dtype=np.int64)
    m = s.size
    chrom = np.asarray(mp.chrom)[s].astype(np.int64) + 1
    pos = np.asarray(mp.pos_bp)[s].astype(np.int64)
    cm = np.asarray(mp.pos_cm)[s].astype(np.float64)
    label = np.array([chrom_label(c, scheme.chrom_style) for c in chrom.tolist()], dtype=str) \
        if m else np.zeros(0, dtype=str)
    if scheme.alleles == "AC":
        ref, alt = np.full(m, "C"), np.full(m, "A")
    else:
        pairs = [p for p in _PAIRS if not (scheme.exclude_ambiguous and p in _AMBIGUOUS)]
        k = streams.get("alleles").integers(0, len(pairs), size=m)
        ref = np.array([pairs[i][0] for i in k.tolist()], dtype=str) if m else np.zeros(0, str)
        alt = np.array([pairs[i][1] for i in k.tolist()], dtype=str) if m else np.zeros(0, str)
    ids = _ids(scheme, label, pos, ref, alt, streams.get("variant_ids"))
    if np.unique(ids).size != m:
        raise ValueError(f"variant id style {scheme.id_style!r} gives duplicate ids (sites "
                         f"sharing a chromosome and position); use id_style='rsid'")
    rng = streams.get("missing_rates")
    rate = rng.uniform(0.0, missingness.genotype_max, size=m)
    rate[rng.random(m) >= missingness.genotype_fraction] = 0.0
    if missingness.genotype_fail:
        if missingness.genotype_fail > m:
            raise ValueError(f"genotype_fail={missingness.genotype_fail} exceeds the {m} sites")
        fail = rng.choice(m, missingness.genotype_fail, replace=False)
        rate[fail] = rng.uniform(missingness.fail_rate, 2 * missingness.fail_rate, size=fail.size)
    return VariantInfo(sites=s, chrom=chrom, label=label, pos=pos, cm=cm, ref=ref, alt=alt,
                       id=ids, missing_rate=rate)
