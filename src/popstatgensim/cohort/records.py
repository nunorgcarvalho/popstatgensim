"""Plain analysis records: the data contracts between the analysis layer and the estimators.

Section 10 of ``docs/architecture/beta_design.md``. Each record is a dataclass of numpy arrays
with light validation in ``__post_init__``. Analysis functions (``grm``, ``gwas``, ``ld_scores``,
``ld_blocks``) produce them from a ``GenotypeView``; estimators consume them. They know nothing
about populations or cohorts, so they can also be built from external data.

Conventions (shared with Falconer and the file formats):

* Sites are global indices into the ``GenomeMap`` (``site``, int64, strictly increasing within a
  record). Records covering different site sets are aligned with :func:`intersect`, which keeps
  the common sites in increasing order; nothing is ever joined on names.
* The effect allele is allele 1, the allele counted by the dosage, named ``"A"``; the other
  allele is ``"C"``. Site names are ``"s{index}"`` wherever a file format needs strings.
* Individuals are global indices (int64), in the row order of the record.

Every record has ``save(path)`` and ``load(path)`` to a ``.npz`` file (plain arrays, loaded with
``allow_pickle=False``); :func:`load` reads any of them. Text exports exist where a standard
format does: GCTA ``.grm.bin`` / ``.grm.N.bin`` / ``.grm.id`` for :class:`GRM`, and the LDSC
munged ``.sumstats`` table for :class:`SumStats`.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["GRM", "SumStats", "LDScores", "LDBlocks", "intersect", "load", "site_names"]

_FORMAT_VERSION = 1


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def site_names(site: np.ndarray) -> np.ndarray:
    """Names ``"s{index}"`` of global site indices, as file formats and string-keyed tools need.

    Parameters
    ----------
    site : (m,) array_like of int

    Returns
    -------
    (m,) ndarray of str
    """
    return np.char.add("s", np.asarray(site, dtype=np.int64).astype(str))


def _vector(name: str, x: Any, dtype, m: int | None = None, *, broadcast: bool = False) -> np.ndarray:
    a = np.asarray(x)
    if broadcast and a.ndim == 0 and m is not None:
        a = np.full(m, a)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if m is not None and a.shape[0] != m:
        raise ValueError(f"{name} has {a.shape[0]} entries, expected {m}")
    if np.dtype(dtype).kind in "iu" and a.size and a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
            raise ValueError(f"{name} must hold integers")
    return np.ascontiguousarray(a, dtype=dtype)


def _sites(name: str, x: Any) -> np.ndarray:
    s = _vector(name, x, np.int64)
    if s.size and (s[0] < 0 or np.any(np.diff(s) <= 0)):
        raise ValueError(f"{name} must hold non-negative, strictly increasing site indices")
    return s


def _positions(have: np.ndarray, want: Any, what: str) -> np.ndarray:
    """Positions in ``have`` (strictly increasing) of the values ``want`` (all must be present)."""
    want = np.asarray(want, dtype=np.int64).reshape(-1)
    pos = np.searchsorted(have, want)
    pos_c = np.minimum(pos, max(len(have) - 1, 0))
    ok = (pos < len(have)) & (have[pos_c] == want) if len(have) else np.zeros(len(want), bool)
    if not np.all(ok):
        raise ValueError(f"{int((~ok).sum())} of the requested {what} are not in the record")
    return pos


def _index_of(have: np.ndarray, want: Any, what: str) -> np.ndarray:
    """Positions in ``have`` (any order, unique) of the values ``want`` (all must be present)."""
    want = np.asarray(want, dtype=np.int64).reshape(-1)
    order = np.argsort(have, kind="stable")
    sorted_have = have[order]
    return order[_positions(sorted_have, want, what)]


def _label(name: str, x: Any) -> str:
    if not isinstance(x, str) or not x:
        raise ValueError(f"{name} must be a non-empty str, got {x!r}")
    if "." in x or any(c.isspace() for c in x):
        raise ValueError(f"{name} must not contain '.' or whitespace, got {x!r}")
    return x


def _save(path: str | os.PathLike, kind: str, arrays: dict[str, Any]) -> None:
    out = {"__record__": np.array(kind), "__version__": np.array(_FORMAT_VERSION)}
    for k, v in arrays.items():
        if v is not None:
            out[k] = np.asarray(v)
    np.savez(path, **out)


def _open(path: str | os.PathLike, kind: str | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    have = str(d.pop("__record__", ""))
    d.pop("__version__", None)
    if kind is not None and have != kind:
        raise ValueError(f"{os.fspath(path)!r} holds a {have or 'non-record'} record, not a {kind}")
    return d


def _scalar(d: dict[str, np.ndarray], key: str, cast, default=None):
    return cast(d[key][()]) if key in d else default


# --------------------------------------------------------------------------------------------
# GRM
# --------------------------------------------------------------------------------------------
@dataclass(eq=False)
class GRM:
    """A relationship matrix over a set of individuals.

    Parameters
    ----------
    K : (n, n) ndarray of float64 or float32
        Symmetric relationship matrix, rows and columns in the order of ``individuals``. It need
        not be positive semi-definite (the cross term of relatedness-disequilibrium regression is
        indefinite).
    n_sites : int
        Number of sites it was computed from (0 for an expected, pedigree-based matrix).
    individuals : (n,) ndarray of int64, optional
        Global indices of the rows; default ``0..n-1``.
    label : str
        Name of the component it models (``"snp"``, ``"ibd"``, ``"pedigree"``, ``"o"``, ...);
        estimators label their parameters with it (``var[<label>]``, ``h2[<label>]``); any
        string is a legal label.
    """

    K: np.ndarray
    n_sites: int
    individuals: np.ndarray | None = None
    label: str = "snp"

    def __post_init__(self) -> None:
        K = np.asarray(self.K)
        if K.dtype.kind != "f":
            K = K.astype(np.float64)
        if K.ndim != 2 or K.shape[0] != K.shape[1]:
            raise ValueError(f"GRM.K must be a square matrix, got shape {K.shape}")
        if not np.all(np.isfinite(K)):
            raise ValueError("GRM.K has missing or infinite values")
        scale = float(np.max(np.abs(K))) if K.size else 0.0
        if K.size and not np.allclose(K, K.T, rtol=0.0, atol=1e-6 * max(scale, 1e-300)):
            raise ValueError("GRM.K is not symmetric")
        self.K = np.ascontiguousarray(K)
        n = K.shape[0]
        if isinstance(self.n_sites, bool) or int(self.n_sites) != self.n_sites or self.n_sites < 0:
            raise ValueError(f"GRM.n_sites must be a non-negative integer, got {self.n_sites!r}")
        self.n_sites = int(self.n_sites)
        ind = np.arange(n, dtype=np.int64) if self.individuals is None else self.individuals
        self.individuals = _vector("GRM.individuals", ind, np.int64, n)
        if len(np.unique(self.individuals)) != n:
            raise ValueError("GRM.individuals has duplicates")
        self.label = _label("GRM.label", self.label)

    @property
    def n(self) -> int:
        """Number of individuals."""
        return self.K.shape[0]

    def subset(self, individuals: Any) -> "GRM":
        """The GRM restricted to (and reordered as) the given global indices, all of which must
        be present."""
        pos = _index_of(self.individuals, individuals, "individuals")
        return GRM(self.K[np.ix_(pos, pos)], self.n_sites, self.individuals[pos], self.label)

    # ---- files ----
    def save(self, path: str | os.PathLike) -> None:
        """Write the record to a ``.npz`` file."""
        _save(path, "GRM", dict(K=self.K, n_sites=self.n_sites, individuals=self.individuals,
                                label=self.label))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "GRM":
        """Read a record written by :meth:`save`."""
        d = _open(path, "GRM")
        return cls(d["K"], int(d["n_sites"]), d["individuals"], str(d["label"]))

    def to_gcta(self, prefix: str | os.PathLike, ids: Any = None) -> list[str]:
        """Write the GCTA binary GRM: ``<prefix>.grm.bin``, ``.grm.N.bin``, ``.grm.id``.

        ``.grm.bin`` holds the lower triangle including the diagonal, row by row, as float32;
        ``.grm.N.bin`` the number of sites (``n_sites``) for every entry, as float32;
        ``.grm.id`` one ``FID<TAB>IID`` line per individual.

        Parameters
        ----------
        prefix : path
        ids : (n,) array_like of str, optional
            Individual ids written as both FID and IID; default the global indices.

        Returns
        -------
        list of str
            The three paths written.
        """
        prefix = os.fspath(prefix)
        n = self.n
        rows, cols = np.tril_indices(n)
        tri = self.K[rows, cols].astype(np.float32)
        ids = self.individuals.astype(str) if ids is None else np.asarray(ids, dtype=str)
        if ids.shape != (n,):
            raise ValueError(f"ids must have one entry per individual ({n})")
        paths = [prefix + ".grm.bin", prefix + ".grm.N.bin", prefix + ".grm.id"]
        tri.tofile(paths[0])
        np.full(tri.shape, self.n_sites, dtype=np.float32).tofile(paths[1])
        with open(paths[2], "w") as f:
            f.writelines(f"{i}\t{i}\n" for i in ids)
        return paths

    @classmethod
    def from_gcta(cls, prefix: str | os.PathLike, label: str = "snp") -> "GRM":
        """Read a GCTA binary GRM (``<prefix>.grm.bin`` and ``.grm.id``; ``.grm.N.bin`` if present).

        Individuals are the IIDs when they are all integers, else ``0..n-1``. ``n_sites`` is the
        largest entry of ``.grm.N.bin`` (0 if the file is absent). Values are float32 in the file
        and returned as float64.
        """
        prefix = os.fspath(prefix)
        with open(prefix + ".grm.id") as f:
            iids = [line.split()[1] for line in f if line.strip()]
        n = len(iids)
        tri = np.fromfile(prefix + ".grm.bin", dtype=np.float32)
        if tri.size != n * (n + 1) // 2:
            raise ValueError(f"{prefix}.grm.bin has {tri.size} values; {n} individuals need {n * (n + 1) // 2}")
        K = np.zeros((n, n))
        rows, cols = np.tril_indices(n)
        K[rows, cols] = tri
        K[cols, rows] = tri
        n_sites = 0
        if os.path.exists(prefix + ".grm.N.bin"):
            N = np.fromfile(prefix + ".grm.N.bin", dtype=np.float32)
            n_sites = int(round(float(N.max()))) if N.size else 0
        try:
            individuals = np.array([int(i) for i in iids], dtype=np.int64)
        except ValueError:
            individuals = None
        return cls(K, n_sites, individuals, label)


# --------------------------------------------------------------------------------------------
# SumStats
# --------------------------------------------------------------------------------------------
_SUMSTATS_ARRAYS = ("site", "chrom", "pos_bp", "beta", "se", "z", "n", "freq")


@dataclass(eq=False, kw_only=True)
class SumStats:
    """Per-site association statistics of one trait.

    Parameters
    ----------
    site : (m,) int64
        Global site indices, strictly increasing.
    chrom : (m,) int64
        Chromosome of each site.
    pos_bp : (m,) int64
        Base-pair position.
    beta, se : (m,) float64
        Per-allele effect of allele ``a1`` (the counted allele) and its standard error.
    n : (m,) float64, or a scalar broadcast to every site
        Sample size per site.
    freq : (m,) float64
        Frequency of allele ``a1`` in the GWAS sample.
    z : (m,) float64, optional
        ``beta / se`` when not given.
    design : str
        ``"population"``, ``"sib_difference"`` or ``"trio"`` (the GWAS design).
    trait : str, optional
        Name of the trait.
    a1, a2 : str
        Effect (counted) and other allele names, ``"A"`` and ``"C"`` by convention.
    neff_summary : dict, optional
        The N_eff summary of this trait's GWAS (`estimators._neff.gwas_columns`: medians and
        harmonic means over sites, the a-priori value, the realized/predicted ratio, the QC
        flag), plain JSON values. Set by `cohort.gwas` for the designs that return a plain
        `SumStats`; kept in the ``.npz`` file; dropped by `subset` (it summarizes the sites the
        GWAS ran on).
    """

    site: np.ndarray
    chrom: np.ndarray
    pos_bp: np.ndarray
    beta: np.ndarray
    se: np.ndarray
    n: np.ndarray
    freq: np.ndarray
    z: np.ndarray = None  # type: ignore[assignment]  # never None after __post_init__ (beta / se)
    design: str = "population"
    trait: str | None = None
    a1: str = "A"
    a2: str = "C"
    neff_summary: dict | None = None

    def __post_init__(self) -> None:
        self.site = _sites("SumStats.site", self.site)
        m = len(self.site)
        self.chrom = _vector("SumStats.chrom", self.chrom, np.int64, m)
        self.pos_bp = _vector("SumStats.pos_bp", self.pos_bp, np.int64, m)
        self.beta = _vector("SumStats.beta", self.beta, np.float64, m)
        self.se = _vector("SumStats.se", self.se, np.float64, m)
        self.n = _vector("SumStats.n", self.n, np.float64, m, broadcast=True)
        self.freq = _vector("SumStats.freq", self.freq, np.float64, m)
        if self.z is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                self.z = self.beta / self.se
        self.z = _vector("SumStats.z", self.z, np.float64, m)
        if not isinstance(self.design, str) or not self.design:
            raise ValueError(f"SumStats.design must be a non-empty str, got {self.design!r}")
        if self.trait is not None and not isinstance(self.trait, str):
            raise ValueError(f"SumStats.trait must be a str or None, got {self.trait!r}")
        if self.a1 == self.a2:
            raise ValueError("SumStats.a1 and a2 must differ")

    @property
    def m(self) -> int:
        """Number of sites."""
        return len(self.site)

    def _meta(self) -> dict[str, Any]:
        return dict(design=self.design, trait=self.trait, a1=self.a1, a2=self.a2)

    def subset(self, sites: Any) -> "SumStats":
        """The record restricted to the given global sites (all must be present), kept in
        increasing order."""
        pos = _positions(self.site, np.unique(np.asarray(sites, dtype=np.int64)), "sites")
        return SumStats(**{k: getattr(self, k)[pos] for k in _SUMSTATS_ARRAYS}, **self._meta())

    def align(self, other: Any) -> tuple["SumStats", Any]:
        """This record and ``other`` (any record with a ``site`` index) restricted to their
        common sites; the same as ``intersect(self, other)``."""
        return intersect(self, other)

    # ---- files ----
    def save(self, path: str | os.PathLike) -> None:
        """Write the record to a ``.npz`` file."""
        extra = {} if self.neff_summary is None else {
            "neff_summary": json.dumps(self.neff_summary, sort_keys=True)}
        _save(path, "SumStats", {**{k: getattr(self, k) for k in _SUMSTATS_ARRAYS}, **self._meta(),
                                 **extra})

    @classmethod
    def load(cls, path: str | os.PathLike) -> "SumStats":
        """Read a record written by :meth:`save`."""
        d = _open(path, "SumStats")
        neff = _scalar(d, "neff_summary", str)
        return cls(**{k: d[k] for k in _SUMSTATS_ARRAYS}, design=str(d["design"]),
                   trait=_scalar(d, "trait", str), a1=str(d["a1"]), a2=str(d["a2"]),
                   neff_summary=None if neff is None else json.loads(neff))

    def to_ldsc(self, path: str | os.PathLike) -> str:
        """Write the LDSC munged-summary-statistics table (``SNP A1 A2 N Z``, tab-separated).

        Site names are ``"s{index}"``; the file is gzipped when ``path`` ends in ``.gz``. Sites
        with a non-finite ``z`` are written as ``NA``, which LDSC skips.

        Returns
        -------
        str
            The path written.
        """
        path = os.fspath(path)
        names = site_names(self.site)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "wt") as f:
            f.write("SNP\tA1\tA2\tN\tZ\n")
            for s, n, z in zip(names, self.n, self.z):
                zs = repr(float(z)) if np.isfinite(z) else "NA"
                f.write(f"{s}\t{self.a1}\t{self.a2}\t{n:.10g}\t{zs}\n")
        return path


# --------------------------------------------------------------------------------------------
# LDScores
# --------------------------------------------------------------------------------------------
@dataclass(eq=False, kw_only=True)
class LDScores:
    """LD Scores of a set of sites in a reference panel.

    Parameters
    ----------
    site : (m,) int64
        Global site indices, strictly increasing.
    l2 : (m,) or (m, n_annot) float64
        LD Score of each site (per annotation).
    m_total : float or (n_annot,) float64
        Number of reference sites behind the scores (per annotation): LDSC's ``M``.
    m_common : float or (n_annot,) float64
        The same over sites with minor allele frequency in [5%, 50%]: LDSC's ``M_5_50``.
    window_cm : float
        Window half-width in centimorgans.
    n_ref : int
        Number of reference individuals.
    annot_names : list of str, optional
        Names of the annotation columns of a two-dimensional ``l2`` (default ``annot1``,
        ``annot2``, ...); partitioned estimators name their parameters after them. (Added to the
        section-10 field list.)
    """

    site: np.ndarray
    l2: np.ndarray
    m_total: Any
    m_common: Any
    window_cm: float
    n_ref: int
    annot_names: list | None = None

    def __post_init__(self) -> None:
        self.site = _sites("LDScores.site", self.site)
        m = len(self.site)
        l2 = np.ascontiguousarray(self.l2, dtype=np.float64)
        if l2.ndim not in (1, 2) or l2.shape[0] != m:
            raise ValueError(f"LDScores.l2 must be ({m},) or ({m}, n_annot), got {l2.shape}")
        self.l2 = l2
        k = 1 if l2.ndim == 1 else l2.shape[1]
        for name in ("m_total", "m_common"):
            v = np.asarray(getattr(self, name), dtype=np.float64)
            if l2.ndim == 1:
                if v.ndim != 0:
                    raise ValueError(f"LDScores.{name} must be a scalar for one annotation")
                setattr(self, name, float(v))
            else:
                v = np.broadcast_to(v, (k,)).copy() if v.ndim == 0 else v
                if v.shape != (k,):
                    raise ValueError(f"LDScores.{name} must have one value per annotation ({k})")
                setattr(self, name, v)
        self.window_cm = float(self.window_cm)
        self.n_ref = int(self.n_ref)
        if l2.ndim == 1:
            if self.annot_names is not None and len(list(self.annot_names)) != 1:
                raise ValueError("LDScores.annot_names: one-dimensional l2 has one annotation")
            self.annot_names = None if self.annot_names is None else [str(x) for x in self.annot_names]
        else:
            names = [f"annot{i + 1}" for i in range(k)] if self.annot_names is None else self.annot_names
            names = [_label("LDScores.annot_names", str(x)) for x in names]
            if len(names) != k or len(set(names)) != k:
                raise ValueError(f"LDScores.annot_names must hold {k} distinct names, got {names}")
            self.annot_names = names

    @property
    def m(self) -> int:
        """Number of sites."""
        return len(self.site)

    @property
    def n_annot(self) -> int:
        """Number of annotation columns (1 for a one-dimensional ``l2``)."""
        return 1 if self.l2.ndim == 1 else self.l2.shape[1]

    def subset(self, sites: Any) -> "LDScores":
        """The record restricted to the given global sites (all must be present). ``m_total``
        and ``m_common`` describe the reference panel and are kept."""
        pos = _positions(self.site, np.unique(np.asarray(sites, dtype=np.int64)), "sites")
        return LDScores(site=self.site[pos], l2=self.l2[pos], m_total=self.m_total,
                        m_common=self.m_common, window_cm=self.window_cm, n_ref=self.n_ref,
                        annot_names=self.annot_names)

    def save(self, path: str | os.PathLike) -> None:
        """Write the record to a ``.npz`` file."""
        _save(path, "LDScores", dict(site=self.site, l2=self.l2, m_total=self.m_total,
                                     m_common=self.m_common, window_cm=self.window_cm, n_ref=self.n_ref,
                                     annot_names=None if self.annot_names is None
                                     else np.array(self.annot_names, dtype=str)))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "LDScores":
        """Read a record written by :meth:`save`."""
        d = _open(path, "LDScores")
        return cls(site=d["site"], l2=d["l2"], m_total=d["m_total"], m_common=d["m_common"],
                   window_cm=float(d["window_cm"]), n_ref=int(d["n_ref"]),
                   annot_names=d["annot_names"].tolist() if "annot_names" in d else None)


# --------------------------------------------------------------------------------------------
# LDBlocks
# --------------------------------------------------------------------------------------------
@dataclass(eq=False, kw_only=True)
class LDBlocks:
    """Dense within-block correlation matrices of a reference panel.

    Parameters
    ----------
    site : (m,) int64
        Global site indices, strictly increasing. (Added to the section-10 field list: the block
        slices index into it.)
    blocks : list of (slice, (w, w) ndarray)
        One entry per block: the positions in ``site`` it covers (a contiguous slice) and the
        correlation matrix of those sites' allele-``"A"`` dosages (float32 by convention). The
        slices partition ``0..m-1`` in order.
    n_ref : int
        Number of reference individuals.
    freq : (m,) float64, optional
        Frequency of allele ``"A"`` in the reference panel. (Added to the section-10 field list:
        PRS-CS converts its per-standardized-genotype effects to per-allele weights with the
        LD panel's frequencies.)
    """

    site: np.ndarray
    blocks: list
    n_ref: int
    freq: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.site = _sites("LDBlocks.site", self.site)
        m = len(self.site)
        out, at = [], 0
        for k, blk in enumerate(self.blocks):
            try:
                sl, r = blk
            except (TypeError, ValueError):
                raise ValueError(f"LDBlocks.blocks[{k}] must be a (slice, matrix) pair") from None
            if not isinstance(sl, slice):
                raise ValueError(f"LDBlocks.blocks[{k}][0] must be a slice")
            start, stop, step = sl.indices(m)
            if step != 1 or start != at or stop < start:
                raise ValueError(f"LDBlocks.blocks must partition the sites in order; block {k} "
                                 f"covers {sl} where position {at} was expected next")
            r = np.asarray(r)
            if r.dtype.kind != "f":
                r = r.astype(np.float32)
            w = stop - start
            if r.shape != (w, w):
                raise ValueError(f"LDBlocks.blocks[{k}] covers {w} sites but its matrix is {r.shape}")
            out.append((slice(start, stop), np.ascontiguousarray(r)))
            at = stop
        if at != m:
            raise ValueError(f"LDBlocks.blocks cover {at} of the {m} sites")
        self.blocks = out
        self.n_ref = int(self.n_ref)
        if self.freq is not None:
            self.freq = _vector("LDBlocks.freq", self.freq, np.float64, m)

    @property
    def m(self) -> int:
        """Number of sites."""
        return len(self.site)

    @property
    def n_blocks(self) -> int:
        """Number of blocks."""
        return len(self.blocks)

    def matrices(self) -> list[np.ndarray]:
        """The correlation matrices, in site order."""
        return [r for _, r in self.blocks]

    def subset(self, sites: Any) -> "LDBlocks":
        """The record restricted to the given global sites (all must be present); each block
        keeps the rows and columns of its retained sites, and emptied blocks are dropped."""
        pos = _positions(self.site, np.unique(np.asarray(sites, dtype=np.int64)), "sites")
        blocks, at = [], 0
        for sl, r in self.blocks:
            inside = pos[(pos >= sl.start) & (pos < sl.stop)] - sl.start
            if len(inside):
                blocks.append((slice(at, at + len(inside)), r[np.ix_(inside, inside)]))
                at += len(inside)
        return LDBlocks(site=self.site[pos], blocks=blocks, n_ref=self.n_ref,
                        freq=None if self.freq is None else self.freq[pos])

    def save(self, path: str | os.PathLike) -> None:
        """Write the record to a ``.npz`` file (block matrices concatenated, with their bounds)."""
        bounds = np.array([[sl.start, sl.stop] for sl, _ in self.blocks], dtype=np.int64).reshape(-1, 2)
        flat = [r.reshape(-1) for _, r in self.blocks]
        dtype = np.result_type(*[r.dtype for _, r in self.blocks]) if flat else np.float32
        values = np.concatenate(flat).astype(dtype) if flat else np.zeros(0, np.float32)
        _save(path, "LDBlocks", dict(site=self.site, bounds=bounds, values=values, n_ref=self.n_ref,
                                     freq=self.freq))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "LDBlocks":
        """Read a record written by :meth:`save`."""
        d = _open(path, "LDBlocks")
        blocks, at = [], 0
        for start, stop in d["bounds"]:
            w = int(stop - start)
            blocks.append((slice(int(start), int(stop)), d["values"][at:at + w * w].reshape(w, w)))
            at += w * w
        return cls(site=d["site"], blocks=blocks, n_ref=int(d["n_ref"]), freq=d.get("freq"))


# --------------------------------------------------------------------------------------------
# alignment and loading
# --------------------------------------------------------------------------------------------
def intersect(*records: Any) -> tuple:
    """Restrict records to the sites they all cover.

    Parameters
    ----------
    *records
        Objects with a ``site`` index (strictly increasing int64) and a ``subset(sites)`` method:
        :class:`SumStats`, :class:`LDScores`, :class:`LDBlocks`, or a ``PolygenicScore``.

    Returns
    -------
    tuple
        The records, in the order given, each restricted to the common sites (increasing order).
        A record that already covers exactly those sites is returned as is.
    """
    if not records:
        return ()
    common = records[0].site
    for r in records[1:]:
        common = np.intersect1d(common, r.site, assume_unique=True)
    return tuple(r if np.array_equal(r.site, common) else r.subset(common) for r in records)


_KINDS = {"GRM": GRM, "SumStats": SumStats, "LDScores": LDScores, "LDBlocks": LDBlocks}


def load(path: str | os.PathLike):
    """Read any record written by a record's ``save`` method."""
    with np.load(path, allow_pickle=False) as f:
        kind = str(f["__record__"]) if "__record__" in f.files else ""
    if kind == "AscertainmentRecord":   # kept in its own module (imports the stage engine)
        from .ascertainment_record import AscertainmentRecord

        return AscertainmentRecord.load(path)
    if kind not in _KINDS:
        raise ValueError(f"{os.fspath(path)!r} is not a popstatgensim record file")
    return _KINDS[kind].load(path)
