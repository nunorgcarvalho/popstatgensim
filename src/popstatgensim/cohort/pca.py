"""Principal components of a genotype view (design section 10).

The components are those of the GRM ``K = Z Zᵀ / m`` of the standardized matrix ``Z`` (``m`` its
polymorphic sites): ``K = U diag(values) Uᵀ``, ``Z = U S Vᵀ`` with ``values = S² / m``.

Two methods:

``"exact"``
    The ``(n, n)`` Gram matrix ``Z Zᵀ`` accumulated by streaming (as in `grm`) and a dense
    symmetric eigendecomposition; loadings from one more streaming pass ``Zᵀ U / S``. Cost
    ``O(n² m + n³)``, memory ``O(n²)``: for small cohorts.
``"randomized"``
    The randomized range finder with power iterations (Halko, Martinsson and Tropp 2011,
    algorithms 4.4 and 5.1) on `GenotypeView.matvec` / `GenotypeView.rmatvec` over ``k + oversample``
    columns at once: ``2 n_iter + 2`` streaming passes (the first also gives ``trace(K)``), memory ``O((n + m)(k + oversample))``.

``"auto"`` picks ``"exact"`` when ``n <= EXACT_MAX_N`` and ``"randomized"`` otherwise.

Backends
--------
``backend="falconer"`` (the default) runs :func:`falconer.pca.pca` on the packed genotypes: the
same standardization, eigenvalues, eigenvectors, loadings, trace and sign convention (exact: equal
to about 1e-14), with genotype products straight from the 2-bit codes (no decoding to floating
point) and, for the randomized method, a block Krylov iteration that stops when every wanted
component's residual is below ``tol`` (default 1e-4), instead of a fixed number of power
iterations: the native randomized method with its default 4 power iterations leaves the
within-group components of a structured sample off by a few percent, Falconer's does not (see
`pca`). ``backend="native"`` is the streaming numpy implementation above, the reference Falconer
is tested against and what needs nothing optional; ``"auto"`` picks Falconer when installed.
``method="auto"`` is each backend's own rule (native: ``n <= EXACT_MAX_N``; Falconer: the smaller
side at most 3000).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.threads import resolve_threads
from .genotypes import as_view
from .grm import _falconer_geno, _symmetrize_upper, _syrk_into
from .gwas import _resolve_backend

__all__ = ["pca", "PCAResult", "EXACT_MAX_N"]

#: Largest cohort for which ``method="auto"`` uses the exact eigendecomposition.
EXACT_MAX_N = 4000


@dataclass
class PCAResult:
    """Leading principal components of a genotype view.

    Attributes
    ----------
    vectors : (n, k) float64
        Eigenvectors of ``K = Z Zᵀ / m`` (unit norm), rows in view order. Sign convention: the
        entry of largest magnitude of each vector is positive.
    values : (k,) float64
        Eigenvalues of ``K``, decreasing.
    loadings : (m, k) float64
        Right singular vectors of ``Z`` (unit norm), with signs matching ``vectors``.
    trace : float
        ``trace(K)``, the sum of all ``n`` eigenvalues (so ``values / trace`` is the share of
        variance explained).
    individuals, sites : int64 arrays
        Global indices of the rows and columns.
    n_sites : int
        Polymorphic sites ``m`` used for the scaling.
    method : str
        ``"exact"`` or ``"randomized"``.
    """

    vectors: np.ndarray
    values: np.ndarray
    loadings: np.ndarray
    trace: float
    individuals: np.ndarray
    sites: np.ndarray
    n_sites: int
    method: str

    @property
    def k(self) -> int:
        return int(self.values.shape[0])

    @property
    def scores(self) -> np.ndarray:
        """(n, k) principal component scores ``U S / sqrt(m) = U sqrt(values)``."""
        return self.vectors * np.sqrt(np.maximum(self.values, 0.0))

    @property
    def explained(self) -> np.ndarray:
        """(k,) share of ``trace(K)`` explained by each component."""
        return self.values / self.trace

    def plot(self, color=None, **options):
        """Scatter plot of the scores (`plotting.plot_pca`); returns the matplotlib figure.

        ``color`` is one value per row (group labels or a continuous value); the options are
        those of `plotting.plot_pca` (``pcs=(1, 2)`` or a list of pairs, ``label``, ``kind``,
        ``ax``, ...). ``Cohort.plot_pca`` fills ``color`` from the cohort.
        """
        from ..plotting.pca import plot_pca

        return plot_pca(self, color, **options)


def _fix_signs(U: np.ndarray, V: np.ndarray) -> None:
    """Flip column pairs so each column of ``U`` has its largest-magnitude entry positive."""
    if U.size == 0:
        return
    idx = np.argmax(np.abs(U), axis=0)
    s = np.sign(U[idx, np.arange(U.shape[1])])
    s[s == 0] = 1.0
    U *= s
    V *= s


def _exact(view, k: int, block_size):
    n = view.n
    G = np.zeros((n, n), dtype=np.float64, order="F")
    tmp = None
    for _, z in view.blocks(block_size, dtype=np.float64):
        tmp = _syrk_into(G, z, tmp)
    _symmetrize_upper(G)
    trace = float(np.trace(G))
    ev, U = np.linalg.eigh(G.T)
    ev, U = ev[::-1][:k], np.ascontiguousarray(U[:, ::-1][:, :k])
    s = np.sqrt(np.maximum(ev, 0.0))
    V = view.rmatvec(U, block_size)
    np.divide(V, s, out=V, where=s > 0)
    return U, s, V, trace


def _randomized(view, k: int, oversample: int, n_iter: int, rng, block_size):
    l = min(k + oversample, view.n, view.m)
    omega = rng.standard_normal((view.m, l))
    Y = np.zeros((view.n, l))
    trace = 0.0
    for sl, z in view.blocks(block_size, dtype=np.float64):      # first pass, plus the trace
        Y += z @ omega[sl]
        trace += float(np.einsum("ij,ij->", z, z))
    Q, _ = np.linalg.qr(Y)
    for _ in range(n_iter):
        W, _ = np.linalg.qr(view.rmatvec(Q, block_size))
        Q, _ = np.linalg.qr(view.matvec(W, block_size))
    Bt = view.rmatvec(Q, block_size)               # (m, l) = (Qᵀ Z)ᵀ
    Vb, s, UbT = np.linalg.svd(Bt, full_matrices=False)
    U = Q @ UbT.T[:, :k]
    return np.ascontiguousarray(U), s[:k], np.ascontiguousarray(Vb[:, :k]), trace


def pca(view, k: int = 10, method: str = "auto", *, oversample: int | None = None,
        n_iter: int | None = None, rng: np.random.Generator | None = None,
        block_size: int | None = None, backend: str = "falconer", tol: float = 1e-4,
        max_iter: int = 50, n_threads: int | None = None) -> PCAResult:
    """Leading ``k`` principal components of a genotype view (or a cohort).

    Parameters
    ----------
    view : GenotypeView or cohort
    k : int
        Number of components (at most ``min(n, m)``).
    method : {"auto", "exact", "randomized"}
        See the module docstring.
    oversample, n_iter : int, optional
        Native backend only (default 10 and 4; passing either with the Falconer backend raises
        ``ValueError``, use ``tol`` and ``max_iter`` there): extra columns and power iterations
        of the randomized range finder. Each power iteration costs two streaming passes. The
        error of a component shrinks like ``(lambda_{k+oversample+1} / lambda_j)^(2 n_iter + 1)``:
        with 4 iterations, components that stand out of the bulk (population structure) come
        out to about 6 significant digits, but components within the groups can be off by a few
        percent; raise ``n_iter`` for more, or use ``"exact"``.
    rng : numpy.random.Generator, optional
        Source of the random test matrix (default ``numpy.random.default_rng(0)``, so results
        are reproducible). With Falconer, its seed is drawn from ``rng``.
    block_size : int, optional
        Sites per block (native; for Falconer, of dense decoding only, which a view never uses).
    backend : {"falconer", "native", "auto"}
        :func:`falconer.pca.pca` on the packed genotypes (default; needs Falconer, an optional
        dependency), the numpy reference, or Falconer when installed and numpy otherwise.
    tol, max_iter : float, int
        Falconer's randomized method: stop when every one of the ``k`` Ritz pairs has relative
        residual at most ``tol`` (eigenvalues then accurate to about ``tol²``), or after
        ``max_iter`` Krylov blocks.
    n_threads : int or None
        Threads of Falconer's kernel and BLAS.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Returns
    -------
    PCAResult
    """
    backend = _resolve_backend(backend)
    view = as_view(view)
    k = int(k)
    if not 1 <= k <= min(view.n, view.m):
        raise ValueError(f"k must be between 1 and min(n, m) = {min(view.n, view.m)}")
    if method not in ("auto", "exact", "randomized"):
        raise ValueError("method must be 'auto', 'exact' or 'randomized'")
    if backend == "falconer":
        if oversample is not None or n_iter is not None:
            raise ValueError("oversample= and n_iter= belong to backend='native'; with Falconer "
                             "the randomized method is controlled by tol= and max_iter=")
        return _pca_falconer(view, k, method, rng, tol, max_iter, n_threads)
    oversample = 10 if oversample is None else oversample
    n_iter = 4 if n_iter is None else n_iter
    if method == "auto":
        method = "exact" if view.n <= EXACT_MAX_N else "randomized"
    p = view.freq
    m_poly = int(np.sum((p > 0) & (p < 1)))
    if m_poly == 0:
        raise ValueError("no polymorphic site in the view")
    if method == "exact":
        U, s, V, trace = _exact(view, k, block_size)
    elif method == "randomized":
        rng = np.random.default_rng(0) if rng is None else rng
        U, s, V, trace = _randomized(view, k, int(oversample), int(n_iter), rng, block_size)
    else:
        raise ValueError("method must be 'auto', 'exact' or 'randomized'")
    _fix_signs(U, V)
    return PCAResult(vectors=U, values=s ** 2 / m_poly, loadings=V, trace=trace / m_poly,
                     individuals=view.individuals, sites=view.sites, n_sites=m_poly,
                     method=method)


def falconer_pca(view, k: int = 10, method: str = "auto", *, rng=None, tol: float = 1e-4,
                 max_iter: int = 50, n_threads: int | None = None):
    """Falconer's own ``falconer.pca.PCAResult`` of a genotype view (or a cohort): what
    `pca` with the Falconer backend computes, with the allele frequencies and
    ``PCAResult.project`` that new rows (a mid-parent, an imputed parental sum / 2) are
    projected with (``falconer.rdr.parental_pcs``). Same arguments and defaults as `pca`, so its
    ``scores`` are those of ``pca(view, k, method)``."""
    from ..estimators._falconer import falconer

    seed = 0 if rng is None else int(rng.integers(2 ** 32))
    return falconer("pca").pca(_falconer_geno(as_view(view)), int(k), method, tol=tol,
                               max_iter=max_iter, seed=seed,
                               n_threads=resolve_threads(n_threads))


def _pca_falconer(view, k, method, rng, tol, max_iter, n_threads) -> PCAResult:
    res = falconer_pca(view, k, method, rng=rng, tol=tol, max_iter=max_iter, n_threads=n_threads)
    return PCAResult(vectors=res.vectors, values=res.values, loadings=res.loadings,
                     trace=float(res.trace), individuals=view.individuals, sites=view.sites,
                     n_sites=int(res.n_sites), method=res.method)
