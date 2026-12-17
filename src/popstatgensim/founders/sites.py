"""Which of a tree sequence's sites become the founders' sites (the genome slot, design note
``deep_time_design.md`` section 5.1; review section 6.4).

Founders from the long time scale bring their own sites: every site where a mutation segregates
among them. The genome slot (`study.genome.Sites`) then says which to keep:

- ``"sequence"``: every site polymorphic among the founders;
- ``"maf>=x"``: those whose minor allele frequency among the founders is at least ``x``
  (``0 < x <= 0.5``);
- ``"array"``: an ascertained subset with a genotyping array's density and spectrum, by the
  versioned rule below (`ARRAY_RULES`);
- ``"positions"``: the sites at given (chromosome, base-pair) positions.

All rules read only the founders' realized frequencies and the sites' positions, never a random
draw, so a selection is a pure function of the tree sequences and the rule.

The array rule, version 1 (``"array"`` is ``"array/1"``)
--------------------------------------------------------
Defined once and versioned, because every LD-based check inherits it (review 6.4). On each
chromosome:

1. **Density.** The number of sites kept is the UK Biobank array's per-base-pair density times
   the chromosome's length (the span of its genetic map): 716,197 autosomal sites over the
   2,881,033,286 bp of the GRCh37 autosomes, about 248.6 per Mb, rounded to the nearest
   integer.
2. **Spectrum.** That number is shared among the bins of the array's minor allele frequency
   histogram (`founders.spectra`, ``"ukb_array"``) in proportion to the bins' counts (largest
   remainders), and each bin's share is drawn from the chromosome's sites whose founder minor
   allele frequency falls in it (half-open bins ``[lo, hi)``, the last one closed). A bin with
   fewer sites than its share keeps them all; the shortfall is not moved to other bins (a small
   founder sample cannot carry the array's rarest bins, and the selection says so in its
   report rather than distorting the common bins).
3. **Spacing.** Within a bin, the sites kept are spread evenly along the chromosome by rank:
   with ``n`` candidates in position order and ``k`` to keep, those at ranks
   ``round((i + 1/2) n / k - 1/2)`` for ``i = 0..k-1``.

Not in version 1: the array's preference for tag SNPs (sites chosen to tag LD blocks), which
may explain part of the short-range LD difference between sequence sites and the array (study
section 10). A later version may add it; version 1 stays as written.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["SiteRule", "parse_rule", "select_sites", "select_array_sites",
           "ArrayShortfallError", "ARRAY_RULES", "SiteSelection"]


class ArrayShortfallError(ValueError):
    """Raised when strict array site selection encounters MAF or spatial window shortfall."""

#: The array rules by version: density (sites per bp) and the spectrum's name.
ARRAY_RULES: dict[int, dict] = {
    1: {"spectrum": "ukb_array", "n_sites": 716197, "genome_bp": 2881033286,
        "spacing": "rank", "tag_preference": False},
}
#: The version ``"array"`` means.
ARRAY_VERSION = 1


@dataclass(frozen=True)
class SiteRule:
    """A parsed selection rule: ``kind`` in ("sequence", "maf", "array", "positions"), with
    ``maf`` the threshold of ``"maf>=x"`` and ``version`` that of ``"array/<v>"``."""

    kind: str
    maf: float | None = None
    version: int | None = None

    @property
    def label(self) -> str:
        if self.kind == "maf":
            return f"maf>={self.maf:g}"
        if self.kind == "array":
            return f"array/{self.version}"
        return self.kind


def parse_rule(select: str) -> SiteRule:
    """Parse a genome slot's ``select`` value (raises ValueError)."""
    s = str(select).strip()
    if s in ("sequence", "positions"):
        return SiteRule(s)
    if s.startswith("maf>="):
        try:
            x = float(s[5:])
        except ValueError:
            raise ValueError(f"cannot read the threshold of {select!r}") from None
        if not 0 < x <= 0.5:
            raise ValueError(f"{select!r}: the MAF threshold must be in (0, 0.5]")
        return SiteRule("maf", maf=x)
    if s == "array" or s.startswith("array/"):
        v = ARRAY_VERSION if s == "array" else s[6:]
        try:
            v = int(v)
        except ValueError:
            raise ValueError(f"cannot read the version of {select!r}") from None
        if v not in ARRAY_RULES:
            raise ValueError(f"{select!r}: no array rule version {v} (versions: "
                             f"{sorted(ARRAY_RULES)})")
        return SiteRule("array", version=v)
    raise ValueError(f"select must be 'sequence', 'maf>=<x>', 'array', 'array/<v>' or "
                     f"'positions', got {select!r}")


@dataclass
class SiteSelection:
    """The sites a rule kept on each chromosome, with a report (aggregates only)."""

    rule: SiteRule
    site_ids: list[np.ndarray]
    report: dict = field(default_factory=dict)


def _spread(n: int, k: int) -> np.ndarray:
    """Ranks of ``k`` of ``n`` items spread evenly (step 3 of the array rule)."""
    if k >= n:
        return np.arange(n, dtype=np.int64)
    i = np.arange(k, dtype=np.float64)
    r = np.rint((i + 0.5) * n / k - 0.5).astype(np.int64)
    return np.clip(r, 0, n - 1)


def _shares(total: int, probs: np.ndarray) -> np.ndarray:
    """Largest-remainder apportionment of ``total`` by ``probs``."""
    raw = total * probs
    base = np.floor(raw).astype(np.int64)
    rest = int(total - base.sum())
    if rest > 0:
        order = np.argsort(-(raw - base), kind="stable")
        base[order[:rest]] += 1
    return base


def select_array_sites(maf: np.ndarray, length_bp: float, version: int = ARRAY_VERSION, *,
                       positions: np.ndarray | None = None, strict: bool = False,
                       window_bp: float = 1_000_000.0) -> tuple[np.ndarray, dict]:
    """Select ascertained array sites matching ``ARRAY_RULES[version]`` MAF spectrum and density.

    Parameters
    ----------
    maf : (S,) float array
        Minor allele frequencies of polymorphic candidate sites (in position order).
    length_bp : float
        Chromosome span in base pairs.
    version : int
        Version of `ARRAY_RULES`.
    positions : (S,) float array, optional
        Base-pair positions of candidate sites (for spatial window shortfall checks).
    strict : bool
        If True, raise `ArrayShortfallError` if any MAF bin or spatial window has shortfall.
    window_bp : float
        Spatial window width in bp used to verify uniform spatial coverage when ``positions``
        is provided (default 1 Mb).
    """
    from .spectra import allele_spectrum

    rule = ARRAY_RULES[version]
    sp = allele_spectrum(rule["spectrum"])
    target = int(round(rule["n_sites"] / rule["genome_bp"] * float(length_bp)))
    want = _shares(target, sp.probs)
    edges = sp.edges
    b = np.searchsorted(edges, maf, side="right") - 1
    b[maf == edges[-1]] = edges.size - 2                  # the last bin is closed
    keep = []
    short = 0
    bin_shortfalls: dict[int, int] = {}
    for j in range(want.shape[0]):
        cand = np.flatnonzero(b == j)
        k = int(want[j])
        if k == 0:
            continue
        if cand.size == 0:
            short += k
            bin_shortfalls[j] = k
            continue
        if cand.size < k:
            deficit = k - int(cand.size)
            short += deficit
            bin_shortfalls[j] = deficit
        keep.append(cand[_spread(cand.size, k)])
    ids = np.unique(np.concatenate(keep)) if keep else np.zeros(0, np.int64)

    window_shortfall = 0
    if positions is not None and positions.size > 0 and target > 0:
        pos = np.asarray(positions, dtype=np.float64)
        span = float(pos[-1] - pos[0])
        if span >= 2.0 * window_bp:
            n_win = max(1, int(round(span / window_bp)))
            exp_per_win = target / n_win
            if exp_per_win >= 5.0:
                w_edges = np.linspace(pos[0], pos[-1], n_win + 1)
                kept_pos = pos[ids] if ids.size else np.empty(0, dtype=np.float64)
                kept_win = np.histogram(kept_pos, bins=w_edges)[0]
                cand_win = np.histogram(pos, bins=w_edges)[0]
                # A window with expected >= 5 sites is short if it got 0 kept sites
                # (skip multi-Mb unsequenced gaps like centromeres where cand_win == 0 only
                # when adjacent windows are also empty; on continuous regions every window
                # should have sites).
                max_gap = float(np.diff(pos).max()) if pos.size > 1 else 0.0
                if max_gap < 3.0 * window_bp:
                    window_shortfall = int((kept_win == 0).sum())
                else:
                    window_shortfall = int(((cand_win > 0) & (kept_win == 0)).sum())

    report = {"target": target, "shortfall": int(short),
              "window_shortfall": int(window_shortfall)}
    if bin_shortfalls:
        report["bin_shortfalls"] = bin_shortfalls
    if strict and (short > 0 or window_shortfall > 0):
        raise ArrayShortfallError(
            f"array site selection shortfall: {short} MAF-bin sites short "
            f"(bins {sorted(bin_shortfalls)}), {window_shortfall} empty spatial windows "
            f"(target={target}, kept={ids.size})"
        )
    return ids, report


def _array_select(maf: np.ndarray, length_bp: float, version: int, *,
                  positions: np.ndarray | None = None, strict: bool = False) -> tuple[np.ndarray, dict]:
    return select_array_sites(maf, length_bp, version, positions=positions, strict=strict)


def select_sites(rule: SiteRule, counts: list[np.ndarray], n_haplotypes: int,
                 positions: list[np.ndarray], lengths: list[float],
                 wanted: list[np.ndarray] | None = None, *,
                 strict_array: bool = False) -> SiteSelection:
    """Apply ``rule`` chromosome by chromosome.

    Parameters
    ----------
    counts : list of (S_c,) int arrays
        Allele-1 counts among the founders at every site of each chromosome's tree sequence.
    n_haplotypes : int
    positions : list of (S_c,) arrays
        The sites' base-pair positions.
    lengths : list of float
        Each chromosome's length in bp (the span of its genetic map), for the array density.
    wanted : list of int arrays, optional
        For ``"positions"``: the base-pair positions wanted on each chromosome.
    strict_array : bool
        If True and ``rule.kind == "array"``, raise `ArrayShortfallError` on any MAF or
        spatial window bin shortfall.
    """
    ids, rep = [], {"rule": rule.label, "per_chromosome": []}
    for c, cnt in enumerate(counts):
        cnt = np.asarray(cnt, dtype=np.int64)
        p = cnt / n_haplotypes
        poly = (cnt > 0) & (cnt < n_haplotypes)
        maf = np.minimum(p, 1.0 - p)
        info = {"sites": int(cnt.shape[0]), "polymorphic": int(poly.sum())}
        if rule.kind == "sequence":
            sel = np.flatnonzero(poly)
        elif rule.kind == "maf":
            sel = np.flatnonzero(poly & (maf >= rule.maf - 1e-12))
        elif rule.kind == "array":
            cand = np.flatnonzero(poly)
            sub, extra = _array_select(maf[cand], lengths[c], rule.version,
                                       positions=positions[c][cand], strict=strict_array)
            sel = cand[sub]
            info.update(extra)
        else:
            if wanted is None:
                raise ValueError("select 'positions' needs the positions")
            w = np.asarray(wanted[c], dtype=np.float64)
            pos = np.asarray(positions[c], dtype=np.float64)
            j = np.searchsorted(pos, w)
            ok = (j < pos.shape[0]) & (pos[np.minimum(j, pos.shape[0] - 1)] == w) \
                if pos.shape[0] else np.zeros(w.shape[0], bool)
            sel = np.unique(j[ok]).astype(np.int64)
            info["requested"] = int(w.shape[0])
            info["missing"] = int((~ok).sum())
        info["kept"] = int(sel.shape[0])
        rep["per_chromosome"].append(info)
        ids.append(sel.astype(np.int64))
    rep["kept"] = int(sum(i.shape[0] for i in ids))
    return SiteSelection(rule, ids, rep)
