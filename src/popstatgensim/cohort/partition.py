"""SNP-partitioned genetic relationship matrices (one streaming pass).

`grm_partition` splits the polymorphic sites of a view into disjoint classes (by functional
annotation, minor allele frequency bin, LD Score bin, ...) and returns one GRM per class,
``K_k = Z_k Z_kᵀ / D_k`` with the normalization of `cohort.grm.grm` applied to the class's own
sites. Fitted together (``estimators.greml(..., components="snp_partition")``) they give each
class's variance and, with the SNP counts, its enrichment (share of the genetic variance over
share of the SNPs).

Weighted back, the classes reproduce the single GRM: ``Σ_k D_k K_k = D K`` with ``D_k`` the sum of
the class's site weights (``D_k = m_k``, the polymorphic SNP count, at the default ``alpha =
-1``).

Backends: ``backend="falconer"`` (the default) builds the classes with :func:`falconer.grm.build`
(``classes=``) on the packed genotypes, ``"native"`` is the numpy reference, ``"auto"`` picks
Falconer when installed (see `cohort.grm` for the agreement, a few 1e-7 to 1e-6, and the memory).

Memory: natively one ``(n, n)`` float64 accumulator per class (plus one float32 block product), so
``K`` classes cost ``K`` times the memory of a single GRM. With Falconer one packed float32
triangle (``2 n²`` bytes) per class, which the records keep as they are (packed `GRM` records;
``GRM.K`` expands one to a dense ``dtype`` array on demand).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core.threads import resolve_threads
from .genotypes import as_view
from .grm import _falconer_geno, _packed_record, _site_weights, _symmetrize_upper, _syrk_into
from .gwas import _resolve_backend
from .records import GRM

__all__ = ["GRMPartition", "grm_partition", "PARTITION_PRESETS"]

#: Named bin specifications for ``partition=``: ``("maf", edges)`` bins the minor allele
#: frequency at ``edges`` (bin ``i`` holds ``edges[i-1] <= maf < edges[i]``), ``("ld", q)`` cuts
#: the LD Scores of the polymorphic sites into ``q`` equal-count classes, ``("ld", edges)`` at
#: the given scores.
PARTITION_PRESETS: dict[str, tuple] = {
    "maf2": ("maf", (0.05,)),
    "maf3": ("maf", (0.01, 0.05)),
    "maf5": ("maf", (0.01, 0.05, 0.1, 0.25)),
    "ld_median": ("ld", 2),
    "ld_tertiles": ("ld", 3),
    "ld_quartiles": ("ld", 4),
    "ld_quintiles": ("ld", 5),
}


@dataclass
class GRMPartition:
    """The GRMs of a partition of a view's polymorphic sites.

    Attributes
    ----------
    grms : list of GRM
        One per class, in class order; ``grm.label`` is the class name and ``grm.n_sites`` its
        polymorphic SNP count.
    labels : list of str
    counts : (K,) int ndarray
        Polymorphic sites per class.
    denominators : (K,) float ndarray
        ``D_k`` (equal to ``counts`` at ``alpha = -1``).
    codes : (m,) int ndarray
        Class index of each site of the view (``-1``: unassigned or monomorphic).
    sites : (m,) int ndarray
        Global indices of the view's sites (``codes`` is aligned with them).
    alpha : float
    """

    grms: list
    labels: list
    counts: np.ndarray
    denominators: np.ndarray
    codes: np.ndarray = field(repr=False)
    sites: np.ndarray = field(repr=False)
    alpha: float = -1.0

    def __iter__(self):
        return iter(self.grms)

    def __len__(self) -> int:
        return len(self.grms)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.grms[self.labels.index(key)]
        return self.grms[key]

    def combined(self) -> np.ndarray:
        """``Σ_k D_k K_k / Σ_k D_k``: the single GRM of all the sites the classes cover."""
        w = self.denominators / self.denominators.sum()
        out = np.zeros((self.grms[0].n, self.grms[0].n))
        for wk, g in zip(w, self.grms):
            out += wk * g.K
        return out


def _bin_labels(prefix: str, edges, lo: float, hi: float) -> list:
    def f(x):                      # GRM labels may not contain '.'
        return f"{x:g}".replace(".", "p").replace("-", "m").replace("+", "")

    e = [lo, *[float(x) for x in edges], hi]
    return [f"{prefix}_{f(a)}_{f(b)}" for a, b in zip(e[:-1], e[1:])]


def _resolve(view, partition, names, rest, ld_scores, ld_window_cm, poly):
    """``(codes (m,) with -1 unassigned, labels)``."""
    m = view.m
    if isinstance(partition, str):
        if partition not in PARTITION_PRESETS:
            raise ValueError(f"unknown partition preset {partition!r}; presets: "
                             f"{sorted(PARTITION_PRESETS)}")
        partition = PARTITION_PRESETS[partition]
    if isinstance(partition, tuple) and partition and partition[0] in ("maf", "ld"):
        kind, spec = partition[0], partition[1]
        codes = np.full(m, -1, dtype=np.int64)
        if kind == "maf":
            edges = np.sort(np.asarray(spec, dtype=np.float64).reshape(-1))
            if edges.size == 0 or edges.min() <= 0 or edges.max() >= 0.5:
                raise ValueError("MAF edges must lie strictly between 0 and 0.5")
            p = np.asarray(view.freq)
            codes[poly] = np.digitize(np.minimum(p, 1 - p)[poly], edges)
            labels = _bin_labels("maf", edges, 0.0, 0.5)
        else:
            if ld_scores is None:
                from ..estimators.ldsc import ld_scores as falconer_ld_scores

                sc = falconer_ld_scores(view, window_cm=ld_window_cm)
                l2 = np.zeros(m)                  # monomorphic sites get no score (and no class)
                order = np.argsort(view.sites)
                l2[order[np.searchsorted(view.sites[order], sc.site)]] = sc.l2
            else:
                l2 = np.asarray(getattr(ld_scores, "l2", ld_scores), dtype=np.float64)
                if l2.ndim == 2 and l2.shape[1] == 1:
                    l2 = l2[:, 0]
                if l2.shape != (m,):
                    raise ValueError(f"ld_scores must hold one score per site of the view ({m})")
            if np.ndim(spec) == 0:
                q = int(spec)
                if q < 2:
                    raise ValueError("an LD Score partition needs at least 2 classes")
                edges = np.quantile(l2[poly], np.arange(1, q) / q)
                labels = [f"ld_q{i + 1}" for i in range(q)]
            else:
                edges = np.sort(np.asarray(spec, dtype=np.float64).reshape(-1))
                labels = _bin_labels("ld", edges, -np.inf, np.inf)
            codes[poly] = np.digitize(l2[poly], edges)
        return codes, labels
    if isinstance(partition, Mapping):
        partition = np.column_stack([np.asarray(v, dtype=bool) for v in partition.values()])
        names = list(names) if names is not None else None
        if names is None:
            raise ValueError("internal: mapping partitions carry their names")
    A = np.asarray(partition)
    if A.ndim == 2:
        if A.shape[0] != m:
            raise ValueError(f"an annotation matrix needs one row per site of the view ({m}), "
                             f"got {A.shape[0]}")
        if A.dtype.kind not in "biuf":
            raise TypeError("an annotation matrix must be numeric or boolean")
        on = A != 0
        if (on.sum(axis=1) > 1).any():
            raise ValueError("annotation columns overlap: a partition needs disjoint columns "
                             "(each site in at most one)")
        labels = list(names) if names is not None else [f"annot{k + 1}" for k in range(A.shape[1])]
        if len(labels) != A.shape[1]:
            raise ValueError(f"names has {len(labels)} entries for {A.shape[1]} columns")
        codes = np.where(on.any(axis=1), on.argmax(axis=1), -1).astype(np.int64)
    elif A.ndim == 1:
        if A.shape[0] != m:
            raise ValueError(f"a site-to-label array needs one entry per site of the view ({m}), "
                             f"got {A.shape[0]}")
        if A.dtype.kind == "f":
            missing = np.isnan(A)
        elif A.dtype.kind == "O":
            missing = np.array([x is None or (isinstance(x, float) and np.isnan(x)) for x in A])
        else:
            missing = np.zeros(m, dtype=bool)
        vals = A[~missing]
        uniq = np.unique(vals) if vals.size else vals
        if names is not None:
            labels_in = list(names)
            if set(map(str, labels_in)) != set(map(str, uniq)):
                raise ValueError("names must list exactly the labels present in the partition")
            order = [next(u for u in uniq if str(u) == str(nm)) for nm in labels_in]
            uniq = np.array(order, dtype=object)
        labels = [str(u) for u in uniq]
        codes = np.full(m, -1, dtype=np.int64)
        for k, u in enumerate(uniq):
            codes[(~missing) & (A == u)] = k
    else:
        raise ValueError("partition must be a preset, a (m,) label array, an (m, k) annotation "
                         "matrix, or a mapping of name to boolean mask")
    if rest is not None:
        unassigned = codes < 0
        if unassigned.any():
            labels = [*labels, str(rest)]
            codes[unassigned] = len(labels) - 1
    return codes, labels


def grm_partition(view, partition, *, names=None, rest=None, alpha: float = -1.0,
                  block_size: int | None = None, dtype=np.float64, ld_scores=None,
                  ld_window_cm: float = 1.0, prefix: str = "", backend: str = "falconer",
                  n_threads: int | None = None) -> GRMPartition:
    """One GRM per class of a partition of the view's sites, in one streaming pass.

    Parameters
    ----------
    view : GenotypeView or cohort
    partition
        How to classify the ``m`` sites of the view:

        - a preset name (``PARTITION_PRESETS``: ``"maf2"``, ``"maf3"``, ``"maf5"``,
          ``"ld_median"``, ``"ld_tertiles"``, ``"ld_quartiles"``, ``"ld_quintiles"``) or a pair
          ``("maf", edges)``, ``("ld", n_classes)``, ``("ld", edges)`` (see
          `PARTITION_PRESETS`); MAF is the in-sample minor allele frequency, LD Scores are
          computed on the view (``ld_window_cm``) unless ``ld_scores`` is given (an ``(m,)``
          array or an `LDScores` record of the view's sites); bins use polymorphic sites only;
        - an ``(m,)`` array of labels (strings or integers; ``None`` or NaN: unassigned);
        - an ``(m, k)`` annotation matrix whose columns are disjoint (nonzero = in the class;
          overlapping columns raise), classes named by ``names`` (default ``annot1``, ...);
        - a mapping of class name to boolean ``(m,)`` mask (disjoint).
    names : sequence of str, optional
        Class names (for a label array: its labels in the order wanted).
    rest : str, optional
        Name of one more class collecting the sites left unassigned (so the classes cover every
        polymorphic site and sum to the single GRM). Default: unassigned sites are left out.
    alpha, block_size, dtype
        As in `cohort.grm.grm`.
    prefix : str
        Prepended to every GRM label.
    backend : {"falconer", "native", "auto"}
        :func:`falconer.grm.build` with the classes (default; needs Falconer, an optional
        dependency), the numpy reference, or Falconer when installed and numpy otherwise. The
        view's own in-sample frequencies are handed to Falconer, so both backends agree on which
        sites are monomorphic. The LD Scores of an ``"ld"`` partition are computed on the view
        by Falconer (`estimators.ld_scores`) whatever the backend.
    n_threads : int or None
        Threads of Falconer's kernel and BLAS.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Returns
    -------
    GRMPartition
        Iterating gives the GRM records, labeled by class, each with its polymorphic SNP count
        in ``n_sites``. Monomorphic sites are in no class.

    Raises
    ------
    ValueError
        For overlapping annotations, a named class without polymorphic sites (empty bins of a
        MAF or LD preset are dropped), or fewer than two classes.

    Notes
    -----
    Each GRM is normalized over its own sites (unit expected diagonal), so the variance a
    fitted component reports is the class's own genetic variance. ``Σ_k D_k K_k / Σ_k D_k``
    equals the single GRM of the covered sites (`GRMPartition.combined`).
    """
    backend = _resolve_backend(backend)
    view = as_view(view)
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("a GRM needs distinct individuals")
    alpha = float(alpha)
    scale, denom, poly = _site_weights(view.freq, alpha)
    if isinstance(partition, Mapping):
        if names is None:
            names = list(partition.keys())
    codes, labels = _resolve(view, partition, names, rest, ld_scores, ld_window_cm, poly)
    codes = np.where(poly, codes, -1)
    K = len(labels)
    counts = np.array([int((codes == k).sum()) for k in range(K)], dtype=np.int64)
    if isinstance(partition, str) or (isinstance(partition, tuple) and partition
                                      and partition[0] in ("maf", "ld")):
        keep = np.flatnonzero(counts > 0)              # a bin no site falls in is not a class
        if keep.size < K:
            remap = np.full(K, -1, dtype=np.int64)
            remap[keep] = np.arange(keep.size)
            codes = np.where(codes >= 0, remap[np.maximum(codes, 0)], -1)
            labels = [labels[k] for k in keep]
            counts = counts[keep]
            K = len(labels)
    empty = [labels[k] for k in range(K) if counts[k] == 0]
    if empty:
        raise ValueError(f"partition classes without polymorphic sites: {empty}")
    if K < 2:
        raise ValueError("a partition needs at least two classes")
    if len(set(labels)) != K:
        raise ValueError(f"class names must be distinct, got {labels}")
    D = np.array([denom[codes == k].sum() for k in range(K)])
    if backend == "falconer":
        from ..estimators._falconer import falconer

        res = falconer("grm").build(_falconer_geno(view), classes=codes, class_names=list(range(K)),
                                    names=labels, alpha=alpha, freq=np.asarray(view.freq),
                                    block_snps=block_size,
                                    n_threads=resolve_threads(n_threads))
        grms = [_packed_record(res, k, int(counts[k]), view.individuals, f"{prefix}{labels[k]}",
                               np.dtype(dtype)) for k in range(K)]
        return GRMPartition(grms, [g.label for g in grms], counts, D, codes,
                            np.asarray(view.sites), alpha)
    n = view.n
    acc = [np.zeros((n, n), dtype=np.float64, order="F") for _ in range(K)]
    weighted = alpha != -1.0
    tmp = None
    for sl, z in view.blocks(block_size, dtype=np.float32):
        if weighted:
            z *= scale[sl].astype(np.float32)
        cb = codes[sl]
        for k in np.unique(cb[cb >= 0]):
            tmp = _syrk_into(acc[k], np.ascontiguousarray(z[:, cb == k]), tmp)
    del tmp
    grms = []
    for k in range(K):
        P = acc[k]
        P /= D[k]
        _symmetrize_upper(P)
        grms.append(GRM(P.T.astype(dtype, copy=False), int(counts[k]), view.individuals,
                        f"{prefix}{labels[k]}"))
    return GRMPartition(grms, [g.label for g in grms], counts, D, codes, np.asarray(view.sites),
                        alpha)
