"""LD Score regression through Falconer's in-memory API (``falconer.ldsc``).

Three entry points, all on records aligned by the global ``site`` index:

* :func:`ld_scores`: LD Scores of a genotype panel -> ``LDScores``. ``backend="falconer"`` calls
  :func:`falconer.ldsc.ld_scores` once, with the chromosome of every site (``chrom=``, so
  windows never cross chromosomes) and ``chunk=1`` (exact cM windows);
  ``backend="native"`` is a short numpy reference with the same conventions, for cross-checks
  and for use without Falconer (it is O(m_chr^2) in memory per chromosome).
* :func:`ldsc_h2`: SNP heritability (optionally partitioned) -> ``EstimateResult``.
* :func:`ldsc_rg`: genetic correlation of two traits -> ``EstimateResult``.

Conventions (Falconer's, which are LDSC's; see the ``falconer.ldsc`` module docstring):

* r^2 is LDSC's bias-corrected ``r^2 - (1 - r^2) / (n - 2)`` over the reference individuals,
  with genotypes standardized by the population SD; a site's LD Score includes itself; site k is
  in site j's window when ``|cM_k - cM_j| <= window_cm`` on the same chromosome.
* Sites that are monomorphic in the panel (or heterozygous in every individual) get no LD Score
  and are left out of the ``LDScores`` record.
* ``m_total`` is LDSC's ``M`` (per annotation, the annotation's sum over the scored sites) and
  ``m_common`` its ``M_5_50`` (the same over sites with panel MAF > 0.05).
* The regressions take the signed z of allele ``"A"`` and the per-site ``n`` of ``SumStats``;
  ``h2 = M * slope / mean(N)`` is the heritability of the ``M`` sites (``m="all"``, the default,
  matches a simulated architecture with effects on every site; ``m="common"`` is the command
  line's ``M_5_50``).
* Jackknife blocks are consecutive regression sites in increasing site order (genome order).

Parameter names are Falconer's ``table()`` names (``param[label]``, the annotation as the
label; see ``EstimateResult.get``): ``ldsc_h2``: ``h2``, ``intercept``, ``ratio`` (free intercept
only), ``mean_chisq``, ``lambda_gc``, ``h2_liab`` (with prevalences) and, with several
annotations, ``h2[<annot>]``, ``prop[<annot>]``, ``enrichment[<annot>]``, ``coef[<annot>]``;
``ldsc_rg``: ``rg``, ``gencov``, ``gencov_intercept``, ``h2_1``, ``h2_1_intercept``, ``h2_2``,
``h2_2_intercept``. Any string is a legal annotation name.

The regressions pass ``warn_small=False``: Falconer's "fewer than 200k SNPs" warning is about
real-data LD Score regression and would be printed for nearly every simulated genome.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..cohort.records import LDScores, SumStats, intersect
from ..core.threads import resolve_threads
from ._falconer import falconer
from .result import EstimateResult

if TYPE_CHECKING:
    from ..cohort import Cohort

__all__ = ["ld_scores", "ldsc_h2", "ldsc_rg"]

_COMMON_MAF = 0.05


# --------------------------------------------------------------------------------------------
# LD Scores
# --------------------------------------------------------------------------------------------
def _map_arrays(gmap: Any, m: int) -> tuple[np.ndarray, np.ndarray]:
    if gmap is None:
        raise ValueError("ld_scores needs the sites' chromosomes and cM positions: pass map= (an "
                         "object with chrom and pos_cm, or a (chrom, pos_cm) pair)")
    if isinstance(gmap, tuple) and len(gmap) == 2:
        chrom, pos = gmap
    else:
        chrom, pos = gmap.chrom, gmap.pos_cm
    chrom = np.asarray(chrom, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.float64)
    if chrom.shape != (m,) or pos.shape != (m,):
        raise ValueError(f"map: chrom {chrom.shape} and pos_cm {pos.shape} must have one entry per site ({m})")
    return chrom, pos


def _chromosomes(chrom: np.ndarray, pos: np.ndarray) -> list[tuple[int, slice]]:
    """Contiguous runs of one chromosome, with cM positions non-decreasing in each."""
    starts = np.flatnonzero(np.r_[True, chrom[1:] != chrom[:-1]])
    stops = np.r_[starts[1:], len(chrom)]
    runs = [(int(chrom[a]), slice(int(a), int(b))) for a, b in zip(starts, stops)]
    if len({c for c, _ in runs}) != len(runs):
        raise ValueError("each chromosome's sites must be contiguous (sites sorted by chromosome)")
    for c, sl in runs:
        if np.any(np.diff(pos[sl]) < 0):
            raise ValueError(f"cM positions decrease within chromosome {c}")
    return runs


def _native_chromosome(D: np.ndarray, coords: np.ndarray, window: float, A: np.ndarray):
    """LDSC's LD Scores of one chromosome in plain numpy: (l2 (m, k) NaN where dropped, M (k,),
    M_5_50 (k,), kept (m,))."""
    D = np.asarray(D, dtype=np.float64)
    n, m = D.shape
    freq = D.mean(axis=0) / 2
    maf = np.minimum(freq, 1 - freq)
    kept = (maf > 0) & ~np.all(D == 1, axis=0)
    X = D[:, kept] - D[:, kept].mean(axis=0)
    X /= np.sqrt(np.mean(X * X, axis=0))
    r = X.T @ X / n
    r2 = r * r
    r2 -= (1 - r2) / (n - 2)
    c = coords[kept]
    r2[np.abs(c[:, None] - c[None, :]) > window] = 0.0
    Ak = A[kept]
    l2 = np.full((m, A.shape[1]), np.nan)
    l2[kept] = r2 @ Ak
    return l2, Ak.sum(axis=0), Ak[maf[kept] > _COMMON_MAF].sum(axis=0), kept


def ld_scores(
    genotypes: Any,
    *,
    map: Any = None,
    sites: np.ndarray | None = None,
    window_cm: float = 1.0,
    annot: np.ndarray | None = None,
    annot_names: Sequence[str] | None = None,
    backend: str = "falconer",
    n_threads: int | None = None,
) -> LDScores:
    """LD Scores of a reference panel in exact cM windows.

    Parameters
    ----------
    genotypes : (n, m) array_like of int, or a genotype view
        Dosages (0/1/2) of the reference individuals; or an object with ``packed_bed()``
        (``(m, ceil(n/4))`` PLINK 2-bit, preferred by the Falconer backend) and/or
        ``dosages()``, ``n``, ``sites`` and ``map`` (a ``GenotypeView``).
    map : object with ``chrom`` and ``pos_cm``, or a ``(chrom, pos_cm)`` pair, optional
        Per-site chromosome and genetic position (cM), sites sorted by chromosome; default the
        view's ``map``.
    sites : (m,) array_like of int, optional
        Global site indices of the columns; default the view's ``sites``, else ``0..m-1``.
    window_cm : float
        Window half-width in cM.
    annot : (m,) or (m, k) array_like, optional
        Annotation values per site; ``l2[j, c]`` sums ``r^2_ij annot[i, c]`` over the window.
        Without it the record has a one-dimensional ``l2``.
    annot_names : sequence of str, optional
        Names of the k annotations (default ``annot1``, ...).
    backend : {"falconer", "native"}
        Falconer's C kernel, or the numpy reference.
    n_threads : int or None
        Threads for Falconer's kernel and BLAS.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Returns
    -------
    LDScores
        Over the sites that got a score (monomorphic sites are left out), with ``m_total`` /
        ``m_common`` summed over chromosomes and ``n_ref`` the number of individuals.
    """
    if backend not in ("falconer", "native"):
        raise ValueError(f"backend must be 'falconer' or 'native', got {backend!r}")
    view = hasattr(genotypes, "dosages") or hasattr(genotypes, "packed_bed")
    packed = None
    if view:
        gmap = genotypes.map if map is None else map
        sites = getattr(genotypes, "sites", None) if sites is None else sites
        n = int(genotypes.n)
        if backend == "falconer" and hasattr(genotypes, "packed_bed"):
            packed = np.asarray(genotypes.packed_bed())
            D = None
            m = packed.shape[0]
        else:
            D = np.asarray(genotypes.dosages())
            m = D.shape[1]
    else:
        gmap = map
        D = np.asarray(genotypes)
        if D.ndim != 2:
            raise ValueError(f"genotypes must be an (n, m) dosage matrix, got shape {D.shape}")
        n, m = D.shape
    chrom, pos = _map_arrays(gmap, m)
    sites = np.arange(m, dtype=np.int64) if sites is None else np.asarray(sites, dtype=np.int64)
    if sites.shape != (m,):
        raise ValueError(f"sites must have one entry per column ({m})")
    one_dim = annot is None
    A = np.ones((m, 1)) if annot is None else np.asarray(annot, dtype=np.float64)
    A = A[:, None] if A.ndim == 1 else A
    if A.shape[0] != m:
        raise ValueError(f"annot must have one row per site ({m})")
    k = A.shape[1]
    if n < 3:
        raise ValueError("LD Scores need at least 3 reference individuals")

    runs = _chromosomes(chrom, pos)
    if backend == "native":
        l2 = np.full((m, k), np.nan)
        M = np.zeros(k)
        M_common = np.zeros(k)
        for _, sl in runs:
            lc, mc, mcc, _ = _native_chromosome(D[:, sl], pos[sl], float(window_cm), A[sl])
            l2[sl] = lc
            M += mc
            M_common += mcc
    else:
        fl = falconer("ldsc")
        geno = (packed, n) if packed is not None else D
        res = fl.ld_scores(geno, float(window_cm), coords=pos, annot=A, chunk=1, chrom=chrom,
                           n_threads=resolve_threads(n_threads))
        l2 = np.asarray(res.l2, dtype=np.float64).reshape(m, k)
        M = np.asarray(res.M, dtype=np.float64).reshape(k)
        M_common = np.asarray(res.M_5_50, dtype=np.float64).reshape(k)
    ok = np.all(np.isfinite(l2), axis=1)
    if not ok.any():
        raise ValueError("no site got an LD Score (all monomorphic?)")
    if one_dim:
        return LDScores(site=sites[ok], l2=l2[ok, 0], m_total=float(M[0]), m_common=float(M_common[0]),
                        window_cm=window_cm, n_ref=n)
    return LDScores(site=sites[ok], l2=l2[ok], m_total=M, m_common=M_common, window_cm=window_cm, n_ref=n,
                    annot_names=None if annot_names is None else list(annot_names))


# --------------------------------------------------------------------------------------------
# regressions
# --------------------------------------------------------------------------------------------
def _m_values(ld: LDScores, m: Any) -> tuple[np.ndarray, str]:
    if isinstance(m, str):
        if m == "all":
            return np.atleast_1d(np.asarray(ld.m_total, dtype=np.float64)), "all"
        if m == "common":
            return np.atleast_1d(np.asarray(ld.m_common, dtype=np.float64)), "common"
        raise ValueError(f"m must be 'all', 'common' or per-annotation counts, got {m!r}")
    v = np.atleast_1d(np.asarray(m, dtype=np.float64))
    if v.shape != (ld.n_annot,):
        raise ValueError(f"m must have one value per annotation ({ld.n_annot})")
    return v, "given"


def _reference(records: list, ld: LDScores, weights: LDScores | None, m: Any, messages: list):
    """Intersect the records on site, build Falconer's LDSCReference."""
    fl = falconer("ldsc")
    given = records + [ld] + ([weights] if weights is not None else [])
    aligned = intersect(*given)
    recs, ld_a = list(aligned[: len(records)]), aligned[len(records)]
    w_a = aligned[len(records) + 1] if weights is not None else None
    if ld_a.m < max(r.m for r in given):
        messages.append(f"{ld_a.m} sites common to the summary statistics and LD Scores "
                        f"(of {', '.join(str(r.m) for r in given)})")
    if ld_a.m == 0:
        raise ValueError("no site in common between the summary statistics and the LD Scores")
    if w_a is not None:
        if w_a.n_annot != 1:
            raise ValueError("weights must be a one-annotation LDScores record")
        w = w_a.l2
    elif ld_a.n_annot == 1:
        w = ld_a.l2
    else:
        w = ld_a.l2.sum(axis=1)
        messages.append("regression weights: the row sums of the annotated LD Scores (the "
                        "unpartitioned LD Score when the annotations partition the sites; pass "
                        "weights= otherwise)")
    M, convention = _m_values(ld_a, m)
    names = None if ld_a.n_annot == 1 else ld_a.annot_names
    ref = fl.LDSCReference.from_arrays(ld_a.l2, w, M, names=names)
    return fl, recs, ref, M, convention


def _diag_common(ref, M, convention, raw) -> dict:
    d = dict(m_convention=convention, M=M.tolist(), n_snp=int(raw.n_snp), n_blocks=int(raw.n_blocks),
             two_step=raw.two_step, chisq_max=raw.chisq_max)
    dropped = np.asarray(getattr(ref, "novar_cols", np.zeros(0, bool)), dtype=bool)
    if dropped.any():
        d["annotations_dropped_zero_variance"] = int(dropped.sum())
    return d


def ldsc_h2(
    sumstats: SumStats | Cohort,
    ld: LDScores | str,
    *,
    reference: Any = None,
    window_cm: float = 1.0,
    design: str = "population",
    covariates: Any = None,
    pcs: int = 0,
    weights: LDScores | None = None,
    m: str | Sequence[float] = "all",
    intercept: float | None = None,
    n_blocks: int = 200,
    n_threads: int | None = None,
    truth: Mapping[str, float] | None = None,
    **options: Any,
) -> EstimateResult:
    """SNP heritability by LD Score regression (:func:`falconer.ldsc.h2`).

    Also ``ldsc_h2(cohort, trait, reference=None, window_cm=1.0, design="population",
    covariates=None, pcs=0, ...)``: the GWAS of ``trait`` is run on the cohort
    (`Cohort.gwas`) and the LD Scores are those of ``reference`` (a `Cohort` used as the
    reference panel, default the GWAS cohort itself; `Cohort.ld_scores`, ``window_cm``), so
    ``est.ldsc_h2(cohort, "y", reference=panel, intercept=1.0)`` replaces building the records
    by hand. ``truth=None`` fills ``h2`` (``Var(g_add)/Var(y)`` of the cohort) for a trait
    without a link, ``truth=False`` leaves it out, a dict is used as given; the records
    form needs none of the keywords from ``reference`` to ``pcs``.

    Parameters
    ----------
    sumstats : SumStats
        GWAS of the trait; ``z`` and ``n`` are used.
    ld : LDScores
        Reference LD Scores, one column or several annotations (partitioned h2).
    weights : LDScores, optional
        One-column LD Scores for the regression weights (LDSC's ``--w-ld``); default the LD
        Scores themselves (their row sums when partitioned), restricted to the regression sites.
    m : "all", "common" or (k,) array_like
        The M behind h2 = M slope / N: ``ld.m_total`` (default; effects on every site),
        ``ld.m_common`` (LDSC's M_5_50), or explicit counts per annotation.
    intercept : float or None
        None estimates the intercept; a value fixes it (1.0 for "no intercept").
    n_blocks : int
        Jackknife blocks of consecutive sites.
    n_threads : int or None
        Threads for Falconer's kernel and BLAS. ``None`` (the default) uses the environment's
        thread count (`core.threads`).
    truth : dict, optional
        True values (``h2``, ``h2[<annot>]``, ...).
    **options
        Passed to :func:`falconer.ldsc.h2`: ``two_step``, ``chisq_max``, ``samp_prev``,
        ``pop_prev``, ``warn_small`` (default False here).

    Returns
    -------
    EstimateResult
        ``method="ldsc_h2"``; names in the module docstring; ``raw`` the ``H2Result``.

    Notes
    -----
    **Free or constrained intercept on simulated data.** The intercept absorbs confounding
    (stratification, cryptic relatedness) and must be estimated for real data. A simulation
    without population structure, relatives or ascertainment has no confounding by
    construction, so its true intercept is 1 (up to the sampling noise of the LD Scores) and
    ``intercept=1.0`` is the right choice: it removes a parameter that is otherwise weakly
    identified and gives an unbiased h2 with a much smaller standard error. The free-intercept fit
    separates intercept from slope only through the *variation* of LD Scores across sites; when
    LD is nearly uniform along the genome (independent sites, or a homogeneous LD process) the
    intercept and the slope are almost collinear and the free fit is unusable (huge standard
    errors, arbitrary split between intercept and h2). Small simulated genomes also bias it: on
    6,000 sites with N = 3,000 and h2 = 0.4 the free intercept gave a mean h2 of 0.35 against
    0.395 with the intercept fixed at 1. Estimate the intercept when the simulation includes
    structure or relatives (then it is part of what is being studied), and simulate LD that
    varies across the genome, on many sites, when the free fit is the object of study.
    """
    from ._cohort import is_cohort, ldsc_on_cohort

    if is_cohort(sumstats):
        return ldsc_on_cohort(ldsc_h2, sumstats, ld, reference=reference, window_cm=window_cm,
                              design=design, covariates=covariates, pcs=pcs, truth=truth,
                              weights=weights, m=m, intercept=intercept, n_blocks=n_blocks,
                              n_threads=n_threads, **options)
    t0 = time.time()
    messages: list[str] = []
    fl, (ss,), ref, M, convention = _reference([sumstats], ld, weights, m, messages)
    options.setdefault("warn_small", False)
    raw = fl.h2(ss.z, ss.n, ref, n_blocks=n_blocks, intercept=intercept,
                n_threads=resolve_threads(n_threads), **options)
    diag = _diag_common(ref, M, convention, raw)
    diag["intercept_constrained"] = bool(raw.intercept_constrained)
    er = EstimateResult.from_falconer(raw, "ldsc_h2", truth=truth, diagnostics=diag)
    er.messages = messages + er.messages
    er.timing["wrapper_total"] = time.time() - t0
    return er


def ldsc_rg(
    sumstats_1: SumStats | Cohort,
    sumstats_2: SumStats | str,
    ld: LDScores | str,
    *,
    reference: Any = None,
    window_cm: float = 1.0,
    design: str = "population",
    covariates: Any = None,
    pcs: int = 0,
    weights: LDScores | None = None,
    m: str | Sequence[float] = "all",
    intercepts: tuple = (None, None, None),
    n_blocks: int = 200,
    n_threads: int | None = None,
    truth: Mapping[str, float] | None = None,
    **options: Any,
) -> EstimateResult:
    """Genetic correlation by LD Score regression (:func:`falconer.ldsc.rg`).

    Also ``ldsc_rg(cohort, trait_1, trait_2, reference=None, ...)``: both GWAS are run on the
    cohort and the LD Scores come from ``reference`` (see :func:`ldsc_h2`); no truth is filled
    unless ``truth`` is a dict.

    Parameters
    ----------
    sumstats_1, sumstats_2 : SumStats
        GWAS of the two traits; both count allele ``a1`` (checked by name).
    ld, weights, m, n_blocks, n_threads
        As for :func:`ldsc_h2`.
    intercepts : (h2 intercept 1, h2 intercept 2, gencov intercept)
        None estimates; a value fixes. In a simulation without confounding the h2 intercepts are
        1, and the gencov intercept is ``rho_p N_s / sqrt(N_1 N_2)``, with ``N_s`` the individuals
        in both GWAS and ``rho_p`` their *phenotypic* correlation (genetic and environmental
        parts together): 0 for disjoint samples, so ``(1, 1, 0)``; with overlap either fix it at
        that value or leave it free, ``(1, 1, None)``. Fixing it at 0 with overlapping samples
        biases rg (see :func:`ldsc_h2` for when to fix intercepts).
    truth : dict, optional
        True values (``rg``, ``gencov``, ``h2_1``, ``h2_2``, ...).
    **options
        Passed to :func:`falconer.ldsc.rg`: ``two_step``, ``chisq_max``, ``warn_small``
        (default False here).

    Returns
    -------
    EstimateResult
        ``method="ldsc_rg"``; ``rg``, ``gencov``, ``gencov_intercept``, ``h2_1``,
        ``h2_1_intercept``, ``h2_2``, ``h2_2_intercept``; ``diagnostics`` include
        ``out_of_bounds`` (|rg| > 1.2) and ``h2_out_of_bounds``.
    """
    from ._cohort import is_cohort, ldsc_on_cohort

    if is_cohort(sumstats_1):
        return ldsc_on_cohort(ldsc_rg, sumstats_1, (sumstats_2, ld), reference=reference,
                              window_cm=window_cm, design=design, covariates=covariates, pcs=pcs,
                              truth=truth, weights=weights, m=m, intercepts=intercepts,
                              n_blocks=n_blocks, n_threads=n_threads, **options)
    t0 = time.time()
    if (sumstats_1.a1, sumstats_1.a2) != (sumstats_2.a1, sumstats_2.a2):
        raise ValueError("the two summary statistics count different alleles")
    messages: list[str] = []
    fl, (s1, s2), ref, M, convention = _reference([sumstats_1, sumstats_2], ld, weights, m, messages)
    options.setdefault("warn_small", False)
    raw = fl.rg(s1.z, s1.n, s2.z, s2.n, ref, n_blocks=n_blocks, intercepts=tuple(intercepts),
                n_threads=resolve_threads(n_threads), **options)
    diag = _diag_common(ref, M, convention, raw)
    diag.update(out_of_bounds=bool(raw.out_of_bounds), h2_out_of_bounds=bool(raw.h2_out_of_bounds),
                intercepts=[None if v is None else float(v) for v in intercepts])
    for k in ("z", "p"):
        v = getattr(raw, k)
        diag[f"rg_{k}"] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    er = EstimateResult.from_falconer(raw, "ldsc_rg", truth=truth, diagnostics=diag)
    er.messages = messages + er.messages
    er.timing["wrapper_total"] = time.time() - t0
    return er
