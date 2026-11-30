"""Genome-wide association by closed-form per-site regression on streamed blocks (section 10).

Every design is ordinary least squares of ``y`` on the genotype regressors of one site at a time
plus nuisance terms, solved through the Frisch-Waugh-Lovell theorem: ``y`` and the covariates
are reduced once by an annihilator ``M`` of the nuisance terms, and each block of genotypes is
reduced on the fly, so the per-site fit is a few dot products. Several phenotypes (``y`` of shape
``(n, k)``) share the genotype pass.

Designs
-------
``"population"``
    ``y ~ 1 + covariates + x``. ``M`` removes the mean and the covariates.
``"sib_difference"``
    ``y ~ family + covariates + x``: within-family deviations (``family=`` labels). ``M``
    removes family means, then the within-family part of the covariates. Individuals without a
    label (``-1``) or alone in their family carry no within-family information and are dropped.
    With families of two this is the sibling-difference regression.
``"trio"``
    ``y ~ 1 + covariates + x + (x_mother + x_father)``, parental genotypes from the views
    ``mother=`` and ``father=`` (same sites, rows aligned with ``view``). Reports the direct
    effect (of the own genotype) and the parental effect (of the parental genotype sum) jointly,
    with their sampling covariance.

All effects are per allele ``"A"`` (the counted allele). Residual variance uses the residual
degrees of freedom ``n_used - n_nuisance - n_genotype_terms``; standard errors are the usual OLS
ones (homoskedastic, independent residuals within the reduced model). Sites where a genotype
regressor has no variation left after reduction get NaN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .genotypes import GenotypeView, as_view, default_block_size

__all__ = ["gwas", "gwas_arrays", "TrioSumStats"]

_DESIGNS = ("population", "sib_difference", "trio")


@dataclass
class TrioSumStats:
    """Result of a trio GWAS for one trait.

    Attributes
    ----------
    direct : SumStats
        Effect of the individual's own allele count, holding the parental sum fixed.
    parental : SumStats
        Effect of the parental allele count sum ``x_mother + x_father`` (per parental allele),
        holding the own genotype fixed.
    cov : (m,) float64
        Sampling covariance of the direct and parental estimates at each site.
    """

    direct: object
    parental: object
    cov: np.ndarray

    @property
    def corr(self) -> np.ndarray:
        """Sampling correlation of the direct and parental estimates."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.cov / (self.direct.se * self.parental.se)


class _Reducer:
    """The annihilator ``M`` of the nuisance terms, on the rows kept."""

    def __init__(self, n: int, groups: np.ndarray | None, covariates: np.ndarray | None):
        if groups is None:
            self.keep = np.arange(n, dtype=np.int64)
            gid = np.zeros(n, dtype=np.int64)
        else:
            lab = groups
            ok = lab >= 0
            u, inv, cnt = np.unique(lab[ok], return_inverse=True, return_counts=True)
            multi = np.zeros(n, dtype=bool)
            multi[np.flatnonzero(ok)] = cnt[inv.reshape(-1)] >= 2
            self.keep = np.flatnonzero(multi).astype(np.int64)
            _, gid = np.unique(lab[self.keep], return_inverse=True)
            gid = gid.reshape(-1).astype(np.int64)
        self.gid = gid
        self.n_groups = int(gid.max()) + 1 if gid.size else 0
        self.size = np.bincount(gid, minlength=self.n_groups).astype(np.float64)
        self._A = None
        if self.n_groups > 1:
            import scipy.sparse as sp

            self._A = sp.csr_matrix((np.ones(gid.shape[0]), (np.arange(gid.shape[0]), gid)),
                                    shape=(gid.shape[0], self.n_groups))
        self.n_used = int(self.keep.shape[0])
        self.Q = np.zeros((self.n_used, 0))
        if covariates is not None and covariates.shape[1]:
            from scipy.linalg import qr

            C = self.center(covariates[self.keep])
            Q, R, _ = qr(C, mode="economic", pivoting=True)
            d = np.abs(np.diag(R))
            tol = max(C.shape) * np.finfo(float).eps * (d[0] if d.size else 0.0)
            r = int(np.sum(d > max(tol, 1e-12)))
            self.Q = np.ascontiguousarray(Q[:, :r])
        self.rank = self.n_groups + self.Q.shape[1]

    def center(self, a: np.ndarray) -> np.ndarray:
        """Remove group means (rows already restricted to ``keep``)."""
        a = np.asarray(a, dtype=np.float64)
        if self.n_groups == 1:
            return a - a.mean(axis=0)
        sums = self._A.T @ a
        means = sums / self.size.reshape((-1,) + (1,) * (a.ndim - 1))
        return a - self._A @ means

    def reduce(self, a: np.ndarray) -> np.ndarray:
        """``M a`` for rows already restricted to ``keep``."""
        c = self.center(a)
        if self.Q.shape[1]:
            c = c - self.Q @ (self.Q.T @ c)
        return c


def _as_matrix(name: str, a, n: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] != n:
        raise ValueError(f"{name} must have {n} rows")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} has missing or infinite values")
    return a


def gwas_arrays(view, y, *, covariates=None, design: str = "population", family=None,
                mother=None, father=None, block_size: int | None = None) -> dict:
    """The numerics of `gwas`, returning a dict of plain arrays.

    Keys: ``beta``, ``se`` ((m, k); for ``"trio"`` also ``beta_parental``, ``se_parental``,
    ``cov``), ``freq`` (m,) in the rows used, ``n_used``, ``df``.
    """
    view = as_view(view)
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}")
    n, m = view.n, view.m
    Y = _as_matrix("y", y, n)
    C = None if covariates is None else _as_matrix("covariates", covariates, n)
    groups = None
    if design == "sib_difference":
        if family is None:
            raise ValueError("design='sib_difference' needs family= labels")
        groups = np.asarray(family)
        if groups.shape != (n,) or groups.dtype.kind not in "iu":
            raise ValueError("family must be an (n,) integer array (-1 for no family)")
        groups = groups.astype(np.int64)
    elif family is not None:
        raise ValueError("family= is only used by design='sib_difference'")
    trio = design == "trio"
    if trio:
        if mother is None or father is None:
            raise ValueError("design='trio' needs mother= and father= genotype views")
        mother, father = as_view(mother), as_view(father)
        for v, nm in ((mother, "mother"), (father, "father")):
            if v.n != n or not np.array_equal(v.sites, view.sites):
                raise ValueError(f"{nm} view must have the same sites and number of rows")
    elif mother is not None or father is not None:
        raise ValueError("mother= and father= are only used by design='trio'")

    red = _Reducer(n, groups, C)
    keep = red.keep
    n_terms = 2 if trio else 1
    df = red.n_used - red.rank - n_terms
    if df < 1:
        raise ValueError(f"no residual degrees of freedom ({red.n_used} individuals used)")
    Yr = red.reduce(Y[keep])
    yy = np.einsum("ij,ij->j", Yr, Yr)
    k = Y.shape[1]
    out = {name: np.full((m, k), np.nan) for name in ("beta", "se")}
    if trio:
        for name in ("beta_parental", "se_parental", "cov"):
            out[name] = np.full((m, k), np.nan)
    freq = np.empty(m)
    all_rows = red.n_used == n
    bs = default_block_size(n, 8 * (3 if trio else 1)) if block_size is None else block_size

    def reduced(v: GenotypeView, sl: slice):
        x = v._decode(sl.start, sl.stop)
        x = x if all_rows else x[keep]
        xf = x.astype(np.float64)
        return x, red.reduce(xf)

    tol = 1e-9
    for sl in view.block_slices(bs):
        x, xr = reduced(view, sl)
        freq[sl] = x.sum(axis=0, dtype=np.int64) / (2.0 * red.n_used)
        sxy = xr.T @ Yr                                 # (w, k)
        sxx = np.einsum("ij,ij->j", xr, xr)             # (w,)
        if not trio:
            ok = sxx > tol * red.n_used
            b = sxy[ok] / sxx[ok, None]
            s2 = (yy[None, :] - b * sxy[ok]) / df
            out["beta"][sl][ok] = b
            out["se"][sl][ok] = np.sqrt(s2 / sxx[ok, None])
            continue
        _, tm = reduced(mother, sl)
        _, tf = reduced(father, sl)
        tr = tm + tf
        sty = tr.T @ Yr
        stt = np.einsum("ij,ij->j", tr, tr)
        sxt = np.einsum("ij,ij->j", xr, tr)
        det = sxx * stt - sxt ** 2
        ok = (sxx > tol * red.n_used) & (stt > tol * red.n_used) & (det > tol * sxx * stt)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(ok, 1.0 / det, np.nan)[:, None]
            bd = (stt[:, None] * sxy - sxt[:, None] * sty) * inv
            bp = (sxx[:, None] * sty - sxt[:, None] * sxy) * inv
            s2 = (yy[None, :] - bd * sxy - bp * sty) / df
            out["beta"][sl] = bd
            out["beta_parental"][sl] = bp
            out["se"][sl] = np.sqrt(s2 * stt[:, None] * inv)
            out["se_parental"][sl] = np.sqrt(s2 * sxx[:, None] * inv)
            out["cov"][sl] = -s2 * sxt[:, None] * inv
    out["freq"] = freq
    out["n_used"] = red.n_used
    out["df"] = df
    return out


def gwas(view, y, *, covariates=None, design: str = "population", family=None, mother=None,
         father=None, trait=None, block_size: int | None = None):
    """Per-site association statistics, one streaming pass over the genotypes.

    Parameters
    ----------
    view : GenotypeView or cohort
        Individuals in the rows of ``y``.
    y : (n,) or (n, k) float
        Phenotype(s); no missing values (subset the view instead).
    covariates : (n, q) float, optional
        Fixed effects besides the intercept (an intercept, or a constant column, is implied).
    design : {"population", "sib_difference", "trio"}
        See the module docstring.
    family : (n,) int, optional
        Family labels for ``"sib_difference"`` (``-1``: none).
    mother, father : GenotypeView, optional
        Parental genotypes for ``"trio"``: row ``i`` is the parent of ``view``'s row ``i``.
    trait : str or sequence of str, optional
        Trait name(s) recorded in the result (one per column of ``y``).
    block_size : int, optional
        Sites per block.

    Returns
    -------
    SumStats, or TrioSumStats for ``"trio"``; a list of them (one per column) when ``y`` is 2-D.
        ``beta``/``se`` are per allele ``"A"``; ``n`` is the number of individuals used and
        ``freq`` the frequency of ``"A"`` among them.
    """
    from .records import SumStats  # TODO: module level once records.py is on beta

    view = as_view(view)
    res = gwas_arrays(view, y, covariates=covariates, design=design, family=family,
                      mother=mother, father=father, block_size=block_size)
    multi = np.ndim(y) == 2
    k = res["beta"].shape[1]
    if trait is None or isinstance(trait, str):
        traits = [trait] * k
    else:
        traits = list(trait)
        if len(traits) != k:
            raise ValueError("trait must name every column of y")
    smap = view.store.map
    common = dict(site=view.sites, chrom=smap.chrom[view.sites].astype(np.int64),
                  pos_bp=smap.pos_bp[view.sites], n=float(res["n_used"]), freq=res["freq"],
                  design=design)
    out = []
    for t in range(k):
        direct = SumStats(beta=res["beta"][:, t], se=res["se"][:, t], trait=traits[t], **common)
        if design == "trio":
            parental = SumStats(beta=res["beta_parental"][:, t], se=res["se_parental"][:, t],
                                trait=traits[t], **common)
            out.append(TrioSumStats(direct, parental, res["cov"][:, t].copy()))
        else:
            out.append(direct)
    return out if multi else out[0]
