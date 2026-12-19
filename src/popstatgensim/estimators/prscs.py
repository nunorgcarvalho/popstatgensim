"""PRS-CS through Falconer's in-memory API (``falconer.prscs``), and the polygenic score it yields.

Conversions the wrapper makes (it does no numerics of its own):

* summary statistics and LD blocks are intersected on the ``site`` index (records from the same
  ``GenotypeView`` already agree), so the marginal effects pair *by position* with the rows of
  the LD blocks laid end to end, as Falconer requires; both count allele ``"A"``, so no
  orientation flips are needed;
* marginal effects are Falconer's standardized ``beta / se / sqrt(n)``
  (:func:`falconer.prscs.standardized_marginal`, with the per-site ``n``);
* per-allele weights are Falconer's ``beta_std / sqrt(2 f (1 - f))`` with ``f`` the LD panel's
  frequency (``LDBlocks.freq``; :func:`falconer.prscs.fit` with ``maf=``);
* sites Falconer cannot take are dropped first, with a message: non-finite ``beta``/``se``,
  ``se <= 0``, ``n <= 0``, or a panel frequency outside (0, 1) (monomorphic in the panel).

Parameter names are Falconer's: ``phi`` and ``sigma``, and with ``by_chromosome=True`` one pair
per chromosome labeled by its LD object, ``phi[chr<c>]`` and ``sigma[chr<c>]`` (look them up
with ``result.get("phi", "chr1")``). A list of ``phi`` values gives one
:class:`PolygenicScore` per value, each with the names of a single-value fit (its value is in
``info["phi"]``). Neither has a standard error. The trait is not in the names: one fit is one
trait (``info["trait"]``), as GREML leaves the trait out of single-trait names.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, overload

import numpy as np

from ..cohort.records import LDBlocks, SumStats, intersect
from ..core.threads import resolve_threads
from ._falconer import falconer
from .result import Estimate, EstimateResult, versions

if TYPE_CHECKING:
    from ..cohort import Cohort

__all__ = ["prscs", "PolygenicScore"]


@dataclass(eq=False)
class PolygenicScore:
    """Per-allele weights of a polygenic score over a set of sites.

    Attributes
    ----------
    site : (m,) int64
        Global site indices, strictly increasing.
    weights : (m,) float64
        Effect per copy of allele ``"A"`` (the counted allele); a score is ``dosages @ weights``.
    method : str
    info : dict
        Method details (for PRS-CS: ``phi``, ``n_gwas``, ``n_ref``, ``seed``, ...).
    result : EstimateResult, optional
        The fit's own parameters (PRS-CS: ``phi``, ``sigma``), with truth if given.
    """

    site: np.ndarray
    weights: np.ndarray
    method: str = "prscs"
    info: dict = field(default_factory=dict)
    result: EstimateResult | None = None

    def __post_init__(self) -> None:
        self.site = np.ascontiguousarray(self.site, dtype=np.int64)
        self.weights = np.ascontiguousarray(self.weights, dtype=np.float64)
        if self.site.ndim != 1 or self.weights.shape != self.site.shape:
            raise ValueError(f"site {self.site.shape} and weights {self.weights.shape} must be (m,)")
        if self.site.size and np.any(np.diff(self.site) <= 0):
            raise ValueError("PolygenicScore.site must be strictly increasing")

    @property
    def m(self) -> int:
        """Number of sites."""
        return len(self.site)

    def subset(self, sites: Any) -> "PolygenicScore":
        """The score restricted to the given sites (all must be present; dropped sites simply
        stop contributing)."""
        want = np.unique(np.asarray(sites, dtype=np.int64))
        pos = np.searchsorted(self.site, want)
        if np.any(pos >= self.m) or not np.array_equal(self.site[np.minimum(pos, self.m - 1)], want):
            raise ValueError("some requested sites are not in the score")
        return PolygenicScore(self.site[pos], self.weights[pos], self.method, dict(self.info), self.result)

    def _view_positions(self, view: Any) -> np.ndarray:
        """Positions in ``view`` (a ``GenotypeView``: ``dosages`` takes view positions) of the
        score's global sites; every site must be in the view."""
        vs = np.asarray(view.sites, dtype=np.int64)
        pos = np.searchsorted(vs, self.site)
        found = (pos < vs.size) & (vs[np.minimum(pos, max(vs.size - 1, 0))] == self.site) \
            if vs.size else np.zeros(self.m, dtype=bool)
        if not found.all():
            raise ValueError(f"{int((~found).sum())} of the score's sites are not in the genotype "
                             "view; subset the score to the view's sites first")
        return pos

    def _dosages(self, genotypes: Any) -> np.ndarray:
        view = None
        if hasattr(genotypes, "dosages"):
            view = genotypes
        elif hasattr(genotypes, "genotypes") and hasattr(genotypes.genotypes, "dosages"):
            view = genotypes.genotypes
        if view is not None:
            # the score's sites are global; a view's dosages take view positions
            D = view.dosages(self._view_positions(view) if hasattr(view, "sites") else self.site)
        else:
            D = np.asarray(genotypes)
        if D.ndim != 2 or D.shape[1] != self.m:
            raise ValueError(f"genotypes must be (n, {self.m}) dosages aligned to the score's sites, "
                             f"got shape {D.shape}")
        return D

    def score(self, genotypes: Any) -> np.ndarray:
        """Polygenic scores ``dosages @ weights``.

        Parameters
        ----------
        genotypes : (n, m) array_like, or an object with ``dosages(sites)``
            Counts of allele ``"A"`` at the score's sites, in its site order, or anything that
            returns them from ``dosages(sites)`` (a ``GenotypeView``), or has such a view as
            ``.genotypes`` (a ``Cohort``).

        Returns
        -------
        (n,) ndarray of float64
            Uncentered scores; centering the genotypes would shift every score by one constant.
        """
        D = self._dosages(genotypes)
        return np.asarray(D @ self.weights if D.dtype.kind == "f" else D.astype(np.float64) @ self.weights)

    def evaluate(self, y: np.ndarray, genetic_value: np.ndarray | None = None, *, genotypes: Any = None,
                 scores: np.ndarray | None = None, truth: Mapping[str, float] | None = None) -> EstimateResult:
        """Prediction accuracy of the score in a target sample.

        Parameters
        ----------
        y : (n,) array_like of float
            Phenotype of the target sample; NaN rows are dropped.
        genetic_value : (n,) array_like of float, optional
            The simulator's true genetic value of the same individuals.
        genotypes : see :meth:`score`
            Target genotypes; or give ``scores`` directly.
        scores : (n,) array_like, optional
            Precomputed ``score(genotypes)``.
        truth : dict, optional
            True values (e.g. an expected ``r2_phenotype``).

        Returns
        -------
        EstimateResult
            ``method="pgs_eval"``; ``r2_phenotype`` (squared correlation of score and ``y``) and,
            with ``genetic_value``, ``r2_genetic``; standard errors by the delta method,
            ``2 |r| (1 - r^2) / sqrt(n)``, which is accurate when ``n r^2`` is large and
            understates the error of an ``r^2`` near zero.
        """
        t0 = time.time()
        if scores is None:
            if genotypes is None:
                raise ValueError("give genotypes or scores")
            scores = self.score(genotypes)
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != s.shape:
            raise ValueError(f"y {y.shape} and scores {s.shape} must have the same shape (n,)")
        targets = {"r2_phenotype": y}
        if genetic_value is not None:
            gv = np.asarray(genetic_value, dtype=np.float64)
            if gv.shape != s.shape:
                raise ValueError(f"genetic_value {gv.shape} must be {s.shape}")
            targets["r2_genetic"] = gv
        params, diag = {}, {}
        for name, t in targets.items():
            ok = np.isfinite(t) & np.isfinite(s)
            n = int(ok.sum())
            r = float(np.corrcoef(s[ok], t[ok])[0, 1]) if n > 2 else math.nan
            params[name] = (r * r, 2 * abs(r) * (1 - r * r) / math.sqrt(n) if n > 2 else math.nan)
            diag[f"n_{name}"] = n
            diag[f"r_{name}"] = r
        diag.update(n_sites=self.m, score_method=self.method)
        return EstimateResult(method="pgs_eval", params=params, diagnostics=diag,
                              timing={"total": time.time() - t0}, versions=versions(),
                              truth=None if truth is None else dict(truth))


def _chain_rows(res: Any, k: int, ld_names: list[str] | None) -> list[Estimate]:
    """The ``phi`` and ``sigma`` rows of the k-th value of a phi grid, from Falconer's per-chain
    arrays (axes ``res.chain_axes``), labeled as a single-value fit labels them."""
    axes = list(res.chain_axes)
    phi, sigma = np.asarray(res.phi_est, dtype=np.float64), np.asarray(res.sigma_est, dtype=np.float64)
    if "phi" in axes:
        ax = axes.index("phi")
        phi, sigma = np.take(phi, k, axis=ax), np.take(sigma, k, axis=ax)
        del axes[ax]
    rows = []
    for idx in np.ndindex(phi.shape):
        at = dict(zip(axes, idx))
        label = ld_names[at["ld"]] if "ld" in at and ld_names else None
        rows += [Estimate.of("phi", label, (), phi[idx]), Estimate.of("sigma", label, (), sigma[idx])]
    return rows


def _seed(seed: Any) -> int | None:
    if seed is None or isinstance(seed, (int, np.integer)):
        return None if seed is None else int(seed)
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(2**32))
    raise TypeError(f"seed must be an int, a numpy Generator or None, got {type(seed).__name__}")


@overload
def prscs(
    sumstats: SumStats | Cohort,
    ld_blocks: LDBlocks | str,
    *,
    reference: Any = None,
    block_cm: float = 1.0,
    design: str = "population",
    covariates: Any = None,
    pcs: int = 0,
    phi: list,
    n_iter: int = 1000,
    n_burnin: int = 500,
    seed: int | np.random.Generator | None = None,
    n_threads: int | None = None,
    by_chromosome: bool = False,
    truth: Mapping[str, float] | None = None,
    **options: Any,
) -> list[PolygenicScore]: ...


@overload
def prscs(
    sumstats: SumStats | Cohort,
    ld_blocks: LDBlocks | str,
    *,
    reference: Any = None,
    block_cm: float = 1.0,
    design: str = "population",
    covariates: Any = None,
    pcs: int = 0,
    phi: float | None = None,
    n_iter: int = 1000,
    n_burnin: int = 500,
    seed: int | np.random.Generator | None = None,
    n_threads: int | None = None,
    by_chromosome: bool = False,
    truth: Mapping[str, float] | None = None,
    **options: Any,
) -> PolygenicScore: ...


def prscs(
    sumstats: SumStats | Cohort,
    ld_blocks: LDBlocks | str,
    *,
    reference: Any = None,
    block_cm: float = 1.0,
    design: str = "population",
    covariates: Any = None,
    pcs: int = 0,
    phi: float | list | None = None,
    n_iter: int = 1000,
    n_burnin: int = 500,
    seed: int | np.random.Generator | None = None,
    n_threads: int | None = None,
    by_chromosome: bool = False,
    truth: Mapping[str, float] | None = None,
    **options: Any,
) -> PolygenicScore | list[PolygenicScore]:
    """PRS-CS posterior effects from summary statistics and an LD reference, by Falconer.

    Also ``prscs(cohort, trait, reference=None, block_cm=1.0, design="population",
    covariates=None, pcs=0, ...)``: the GWAS of ``trait`` is run on the cohort (`Cohort.gwas`)
    and the LD blocks (`Cohort.ld_blocks`, ``block_cm``) are those of ``reference`` (a `Cohort`
    used as the reference panel, default the GWAS cohort itself; or an `LDBlocks` record); the other arguments are as
    below.

    Parameters
    ----------
    sumstats : SumStats
        GWAS of the trait (effects of allele ``"A"``).
    ld_blocks : LDBlocks
        Reference LD with the panel frequencies ``freq`` (needed for per-allele weights).
    phi : float, list of float, or None
        Global shrinkage; None learns it (PRS-CS-auto); a list fits every value in one pass and
        returns one score per value.
    n_iter, n_burnin : int
        MCMC length and burn-in (PRS-CS defaults).
    seed : int, numpy Generator or None
        Seed of every chain (Falconer draws from ``RandomState(seed)``, as PRS-CS); a Generator
        is used to draw it. None is not reproducible.
    n_threads : int or None
        Falconer's kernel threads (results do not depend on it).
        ``None`` (the default) uses the environment's thread count (`core.threads`).
    by_chromosome : bool
        One chain per chromosome, each with its own ``phi`` and ``sigma``, as the PRS-CS command
        does; default False shares them over the whole genome (a block must not span two
        chromosomes when True).
    truth : dict, optional
        True values under the ``phi``/``sigma`` names (``phi``, ``phi[chr1]``, ...), attached to
        ``PolygenicScore.result``.
    **options
        Passed to :func:`falconer.prscs.fit` (``a``, ``b``, ``thin``, ``linalg``, ``stream``,
        ``keep_samples``, ``count_kept``) or, for ``psd`` and ``svd_fallback``, to
        :func:`falconer.prscs.ld_from_blocks`.

    Returns
    -------
    PolygenicScore, or a list of them (one per value) when ``phi`` is a list.

    Notes
    -----
    PRS-CS takes one GWAS sample size; when ``sumstats.n`` varies over sites the median is used
    (with a message), while the standardized marginal effects use each site's own ``n``.
    """
    from ._cohort import is_cohort, prscs_on_cohort

    if is_cohort(sumstats):
        return prscs_on_cohort(prscs, sumstats, ld_blocks, reference=reference, block_cm=block_cm,
                               design=design, covariates=covariates, pcs=pcs, phi=phi,
                               n_iter=n_iter, n_burnin=n_burnin, seed=seed, n_threads=n_threads,
                               by_chromosome=by_chromosome, truth=truth, **options)
    fp = falconer("prscs")
    n_threads = resolve_threads(n_threads)
    t0 = time.time()
    if ld_blocks.freq is None:
        raise ValueError("ld_blocks.freq (the LD panel's allele frequencies) is needed to convert "
                         "PRS-CS effects to per-allele weights")
    ss, ld = intersect(sumstats, ld_blocks)
    messages = []
    if ss.m < sumstats.m or ld.m < ld_blocks.m:
        messages.append(f"{ss.m} sites in both the summary statistics ({sumstats.m}) and the LD "
                        f"reference ({ld_blocks.m})")
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(ss.beta) & np.isfinite(ss.se) & (ss.se > 0) & np.isfinite(ss.n) & (ss.n > 0)
              & (ld.freq > 0) & (ld.freq < 1))
    if not ok.all():
        messages.append(f"{int((~ok).sum())} sites dropped: missing or zero-SE statistics, or "
                        f"monomorphic in the LD panel")
        ss, ld = ss.subset(ss.site[ok]), ld.subset(ss.site[ok])
    if ss.m == 0:
        raise ValueError("no site left for PRS-CS")
    beta_mrg = fp.standardized_marginal(beta=ss.beta, se=ss.se, n=ss.n)
    n_gwas = float(np.median(ss.n))
    if not np.all(ss.n == ss.n[0]):
        messages.append(f"GWAS sample size varies over sites; PRS-CS uses the median, {n_gwas:g}")
    ld_opts = {k: options.pop(k) for k in ("psd", "svd_fallback") if k in options}
    seed_used = _seed(seed)

    # LD objects: one for the genome, or one per chromosome
    chroms = None
    groups: list[list[np.ndarray]] = []
    if by_chromosome:
        chroms = []
        for sl, r in ld.blocks:
            c = np.unique(ss.chrom[sl])
            if len(c) != 1:
                raise ValueError("by_chromosome=True needs LD blocks within one chromosome; a block "
                                 f"spans chromosomes {c.tolist()}")
            if not chroms or chroms[-1] != int(c[0]):
                chroms.append(int(c[0]))
                groups.append([])
            groups[-1].append(r)
        if len(set(chroms)) != len(chroms):
            raise ValueError("by_chromosome=True needs each chromosome's sites to be contiguous")
    else:
        groups = [ld.matrices()]
    ld_names = [f"chr{c}" for c in chroms] if by_chromosome else None
    t_ld = time.time()
    lds = []
    try:
        for g in groups:
            lds.append(fp.ld_from_blocks(g, n_threads=n_threads, **ld_opts))
        t_ld = time.time() - t_ld
        res = fp.fit(lds if by_chromosome else lds[0], beta_mrg, n_gwas, phi=phi, n_iter=n_iter,
                     n_burnin=n_burnin, seed=seed_used, n_threads=n_threads, maf=ld.freq,
                     ld_names=ld_names, **options)
    finally:
        for obj in lds:
            obj.close()
    res.timing.setdefault("ld", t_ld)

    phis = list(phi) if isinstance(phi, (list, tuple, np.ndarray)) else [phi]
    multi = len(phis) > 1 or isinstance(phi, (list, tuple, np.ndarray))
    W = res.beta_per_allele.reshape(ss.m, -1)
    out = []
    for k, ph in enumerate(phis):
        diag = dict(n_sites=ss.m, n_gwas=n_gwas, n_ref=ld.n_ref, by_chromosome=bool(by_chromosome),
                    phi_given=None if ph is None else float(ph), seed=seed_used)
        rows = _chain_rows(res, k, ld_names) if multi else None
        er = EstimateResult.from_falconer(res, "prscs", rows=rows, truth=truth, diagnostics=diag)
        er.messages = messages + er.messages
        er.timing["wrapper_total"] = time.time() - t0
        info = dict(phi=None if ph is None else float(ph), n_gwas=n_gwas, n_ref=ld.n_ref, seed=seed_used,
                    n_iter=n_iter, n_burnin=n_burnin, by_chromosome=bool(by_chromosome),
                    trait=ss.trait, design=ss.design)
        out.append(PolygenicScore(ss.site, W[:, k], "prscs", info, er))
    return out if multi else out[0]
