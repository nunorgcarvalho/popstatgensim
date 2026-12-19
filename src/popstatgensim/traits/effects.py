"""Effect-size sampling and calibration for the genetic components (design section 7.1).

Per-allele effects are sampled and calibrated once, against the founders' reference frequencies
``p0``, and never change afterwards. For a correlated set of components (a single component is a
set of one) drawn from the stream ``set.stream``:

1. **Candidate sites**: ``sites`` (default all) with reference MAF ``min(p0, 1 - p0) > maf_min``.
2. **Causal sites**: ``n_causal`` of them (a count, or a fraction of the candidates rounded and at
   least 1; default all), uniformly without replacement, sorted. With ``polymorphic_only`` (the
   default) only candidates carrying both alleles among the founder haplotypes count: fixed
   sites drawn are replaced by further uniform draws (only drawn sites are counted). Shared by the set's members.
3. **Standardized draws** ``beta`` (one column per member), unit variance and correlation matrix
   ``set.corr``: ``beta = sqrt(W) Z`` with ``Z ~ N(0, corr)`` per site and a scale ``W`` shared
   by the members at a site (``W = 1`` for ``"normal"``, ``Exp(1)`` for ``"laplace"``, the
   normalized component variance for a mixture). ``"equal"``: ``beta = 1``;
   ``"equal_symmetric"``: ``beta = 1`` with floor(m/2) random entries set to -1.
4. **Frequency dependence**: ``b0_j = beta_j s_j^(alpha/2)`` with ``s_j = 2 p0_j (1 - p0_j)``,
   so ``Var(b_j)`` is proportional to ``s_j^alpha``. With a declared **annotation** (a
   component's ``annotation=``, a ``Founders.site_attrs`` column) the scale is the declared
   function ``b0_j = beta_j sqrt(f_j)``, ``f_j = V_c s_j^(alpha_c)`` for the class ``c`` of the
   site (`declared_variance`). With ``dist="rademacher"`` (``beta`` an independent fair sign) the
   effect is then exactly ``delta_j sqrt(f(annotation_j, p0_j))``.
5. **Calibration** ``b = c b0`` with, for genic weights ``v_j`` (the variance of the component's
   genotype term at ``p0``; ``2 p0 (1 - p0)`` for ``Additive``):

   - ``"genic"``:    ``c^2 = var / sum_j v_j b0_j^2``           (genic variance exactly ``var``)
   - ``"realized"``: ``c^2 = var / Var_founders(component with b0)``  (exact in the founders)
   - ``"none"``:     ``c^2 = var / sum_j v_j s_j^alpha``        (``var`` in expectation over draws)

Draw order within a set's stream: causal sites, then the scales ``W`` (or signs), then ``Z``.
"""

from __future__ import annotations

import numpy as np

from .architecture import CorrelatedSet
from .components.genetic import GeneticComponent

__all__ = ["candidate_sites", "causal_count", "standardized_draws", "effect_distribution_kurtosis",
           "frequency_scale", "calibration_factor", "sample_set", "explicit_effects", "founder_variance",
           "declared_variance", "annotation_classes", "site_covariates"]

#: Bytes of founder dosages decoded at once by `founder_variance`.
_FOUNDER_BLOCK_BYTES = 2**26


def candidate_sites(n_sites: int, p0: np.ndarray, sites=None, maf_min: float = 0.0) -> np.ndarray:
    """Sorted int64 indices of the sites a causal set may use.

    Parameters
    ----------
    n_sites : int
    p0 : (M,) float64 reference frequencies
    sites : (M,) bool mask, int index array, or None (all)
    maf_min : float
        Keep sites with ``min(p0, 1 - p0) > maf_min``.
    """
    if sites is None:
        idx = np.arange(n_sites, dtype=np.int64)
    elif sites.dtype == np.bool_:
        if sites.shape != (n_sites,):
            raise ValueError(f"a sites mask must have shape ({n_sites},), got {sites.shape}")
        idx = np.flatnonzero(sites).astype(np.int64)
    else:
        idx = np.unique(sites).astype(np.int64)
        if idx.size and idx[-1] >= n_sites:
            raise ValueError(f"site index {idx[-1]} out of range for {n_sites} sites")
    maf = np.minimum(p0[idx], 1.0 - p0[idx])
    return idx[maf > maf_min]


def causal_count(n_causal, n_candidates: int, who: str) -> int:
    """Resolve ``n_causal`` (count, fraction or None) against the number of candidates."""
    if n_candidates == 0:
        raise ValueError(f"{who}: no candidate causal sites (check sites and maf_min)")
    if n_causal is None:
        return n_candidates
    if isinstance(n_causal, float):
        return max(1, int(round(n_causal * n_candidates)))
    if n_causal > n_candidates:
        raise ValueError(f"{who}: n_causal={n_causal} exceeds the {n_candidates} candidate sites")
    return int(n_causal)


def standardized_draws(rng: np.random.Generator, m: int, dist, corr: np.ndarray) -> np.ndarray:
    """(m, k) unit-variance draws with correlation ``corr`` across columns (see module notes)."""
    k = corr.shape[0]
    if dist == "equal":
        return np.ones((m, k))
    if dist == "equal_symmetric":
        signs = np.ones(m)
        signs[rng.permutation(m)[: m // 2]] = -1.0
        return np.repeat(signs[:, None], k, axis=1)
    if dist == "rademacher":
        return np.repeat(rng.choice([-1.0, 1.0], size=m)[:, None], k, axis=1)
    if dist == "normal":
        w = None
    elif dist == "laplace":
        w = rng.exponential(1.0, m)                   # Laplace = N(0, 1) scaled by sqrt(Exp(1))
    else:                                             # ("mixture", weights, variances)
        weights, variances = np.asarray(dist[1]), np.asarray(dist[2])
        p = weights / weights.sum()
        cls = rng.choice(weights.size, size=m, p=p)
        w = variances[cls] / float(p @ variances)    # unit variance for any weights (#31)
    lam, vec = np.linalg.eigh(corr)
    root = vec * np.sqrt(np.clip(lam, 0.0, None))     # corr = root @ root.T
    z = rng.standard_normal((m, k)) @ root.T
    return z if w is None else np.sqrt(w)[:, None] * z


def effect_distribution_kurtosis(dist) -> float:
    """The kurtosis ``E[beta^4] / E[beta^2]^2`` of the standardized draws of an effect distribution
    (what `standardized_draws` samples), from the spec alone: 3 for ``"normal"``, 6 for
    ``"laplace"`` (``E[W^2] = 2`` for the ``Exp(1)`` scale), 1 for ``"equal"``,
    ``"equal_symmetric"`` and ``"rademacher"`` (a constant magnitude), and for a mixture ``("mixture", weights,
    variances)`` ``3 sum_c w_c v_c^2 / (sum_c w_c v_c)^2``."""
    if dist in ("equal", "equal_symmetric", "rademacher"):
        return 1.0
    if dist == "normal":
        return 3.0
    if dist == "laplace":
        return 6.0
    if isinstance(dist, tuple) and len(dist) == 3 and dist[0] == "mixture":
        w, v = np.asarray(dist[1], dtype=float), np.asarray(dist[2], dtype=float)
        w = w / w.sum()
        return float(3.0 * (w @ v ** 2) / (w @ v) ** 2)
    raise ValueError(f"no kurtosis for the effect distribution {dist!r}")


def frequency_scale(p0: np.ndarray, alpha: float) -> np.ndarray:
    """``[2 p0 (1 - p0)]^(alpha / 2)`` at the given sites (all polymorphic)."""
    return (2.0 * p0 * (1.0 - p0)) ** (alpha / 2.0)


def annotation_classes(comp: GeneticComponent, sites: np.ndarray, site_attrs: dict | None,
                       who: str) -> np.ndarray:
    """The annotation class label (``str``) of each of ``sites`` for a component with ``annotation``."""
    col = (site_attrs or {}).get(comp.annotation)
    if col is None:
        raise ValueError(f"{who}: annotation={comp.annotation!r} is not a column of the founders' "
                         f"site_attrs (it has {sorted(site_attrs or {})})")
    return np.asarray(col)[sites].astype(str)


def site_covariates(sites: np.ndarray, p0: np.ndarray, site_attrs: dict | None = None) -> dict:
    """The per-site inputs of the declared effect law at ``sites``: ``"p0"`` (reference frequency)
    and ``"het"`` (``2 p0 (1 - p0)``), plus every ``site_attrs`` column under its own name (the
    annotation, and later the allele's age, say ``"age"``, once the long time scale supplies it)."""
    cov = {name: np.asarray(col)[sites] for name, col in (site_attrs or {}).items()}
    cov["p0"] = p0[sites]
    cov["het"] = 2.0 * p0[sites] * (1.0 - p0[sites])
    return cov


def declared_variance(comp: GeneticComponent, sites: np.ndarray, p0: np.ndarray,
                      site_attrs: dict | None = None, who: str = "") -> np.ndarray:
    """The declared magnitude law ``f_j = E[b0_j^2]`` at ``sites``: a function of the site's
    covariates (`site_covariates`: reference frequency, annotation class, and later allele age)
    and nothing else.

    ``V_c [2 p0 (1 - p0)]^alpha_c`` for the class ``c`` of each site; ``class_variance`` and
    ``class_alpha`` default to 1 and the component's ``alpha`` (a class not listed, or no
    annotation at all, gets the defaults). An age-dependent form is added here: read
    ``cov["age"]`` and multiply a further factor into the returned variance; nothing else in the
    draw, calibration or predicates depends on how ``f`` is built.
    """
    cov = site_covariates(sites, p0, site_attrs)
    s = cov["het"]
    if comp.annotation is None:
        return s ** comp.alpha
    cls = annotation_classes(comp, sites, site_attrs, who)
    var = np.ones(sites.size)
    alpha = np.full(sites.size, float(comp.alpha))
    for label in np.unique(cls):
        hit = cls == label
        var[hit] = (comp.class_variance or {}).get(label, 1.0)
        alpha[hit] = (comp.class_alpha or {}).get(label, comp.alpha)
    return var * s ** alpha


def founder_variance(comp: GeneticComponent, sites: np.ndarray, b: np.ndarray, haplotypes,
                     p0: np.ndarray) -> float:
    """Variance of the component with effects ``b`` at ``sites`` in the founders (np.var).

    Uses ``comp.founder_term``; parental components use the founders' own genotypes as
    stand-ins for parents (see :class:`ParentalGenetic`).
    """
    if haplotypes is None:
        raise ValueError("calibrate='realized' needs the founder haplotypes (founders.haplotypes)")
    k = haplotypes.n_haplotypes
    g = np.zeros(k // 2)
    width = max(1, _FOUNDER_BLOCK_BYTES // max(k, 1))
    factor = 1.0
    for s0 in range(0, sites.size, width):
        sl = slice(s0, s0 + width)
        h = haplotypes.take(sites[sl])
        x = h[0::2].astype(np.int64) + h[1::2]
        term, factor = comp.founder_term(x, p0[sites[sl]])
        g += term @ b[sl]
    return factor * float(np.var(g))


def calibration_factor(comp: GeneticComponent, who: str, sites: np.ndarray, b0: np.ndarray,
                       p0: np.ndarray, haplotypes=None, alpha: float | None = None,
                       expected_sq: np.ndarray | None = None) -> float:
    """The factor ``c`` with ``b = c b0`` (see the module notes); ``var=None`` gives 1.

    ``expected_sq`` is ``E[b0^2]`` at the sites (`declared_variance`) for ``calibrate="none"``;
    default ``[2 p0 (1 - p0)]^alpha``."""
    if comp.var is None:
        return 1.0
    if comp.var == 0:
        return 0.0
    p = p0[sites]
    if comp.calibrate == "genic":
        denom = float(comp.genic_weight(p) @ (b0 * b0))
    elif comp.calibrate == "realized":
        denom = founder_variance(comp, sites, b0, haplotypes, p0)
    else:
        denom = float(comp.genic_weight(p) @ (expected_sq if expected_sq is not None
                                              else (2.0 * p * (1.0 - p)) ** alpha))
    if not denom > 0:
        raise ValueError(f"{who}: cannot calibrate to var={comp.var} with calibrate="
                         f"{comp.calibrate!r}: the uncalibrated variance is {denom}")
    return float(np.sqrt(comp.var / denom))


def _polymorphic(haplotypes, idx: np.ndarray) -> np.ndarray:
    """Bool mask: the founder haplotypes carry both alleles at each site of ``idx``."""
    if hasattr(haplotypes, "polymorphic"):
        return np.asarray(haplotypes.polymorphic(idx), dtype=bool)
    f = np.asarray(haplotypes.allele_freq(idx), dtype=np.float64)
    return (f > 0) & (f < 1)


def _require_polymorphic(found: int, wanted: int, n_causal, who: str) -> None:
    """Raise when no polymorphic candidate exists, or fewer than a count ``n_causal`` asks for."""
    if found == 0:
        raise ValueError(f"{who}: no candidate causal site is polymorphic in the founders "
                         "(polymorphic_only=False allows fixed sites)")
    if found < wanted and isinstance(n_causal, int):
        raise ValueError(f"{who}: n_causal={n_causal} exceeds the {found} candidate sites "
                         "polymorphic in the founders (polymorphic_only=False allows fixed sites)")


def _draw_polymorphic(haplotypes, cand: np.ndarray, order: np.ndarray, rng, m: int,
                      n_causal, who: str) -> np.ndarray:
    """Replace the sites of ``order`` (a uniform draw of ``m`` candidates) that are fixed in the
    founders by further uniform draws from the other candidates.

    Only the sites drawn are counted (stream blocks, for lazy founders), never every candidate.
    The result is a uniform draw without replacement from the polymorphic candidates, and equals
    ``order`` when none is fixed. If the candidates run out, a count ``n_causal`` is an error and
    a fraction keeps what exists.
    """
    keep = order[_polymorphic(haplotypes, order)]
    if keep.size == m:
        return order
    rest = rng.permutation(np.setdiff1d(cand, order, assume_unique=True))
    chunk = max(64, 2 * (m - keep.size))
    pos = 0
    while keep.size < m and pos < rest.size:
        part = rest[pos:pos + chunk]
        pos += part.size
        keep = np.concatenate([keep, part[_polymorphic(haplotypes, part)]])
    _require_polymorphic(keep.size, m, n_causal, who)
    return keep[:m]


def sample_set(cset: CorrelatedSet, comps: list[GeneticComponent], p0: np.ndarray,
               rng: np.random.Generator, haplotypes=None,
               site_attrs: dict | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Causal sites and per-allele effects of every member of a correlated set.

    ``site_attrs`` (the founders' per-site columns) supplies the annotation of members that
    declare one.

    Returns ``{label: (sites int64, b float64)}``; members share the ``sites`` array.
    """
    who = " + ".join(cset.members)
    cand = candidate_sites(p0.shape[0], p0, cset.sites, cset.maf_min)
    m = causal_count(cset.n_causal, cand.size, who)
    # An explicit causal set (an index array ``sites`` with no ``n_causal``) is taken as given.
    explicit = cset.sites is not None and cset.n_causal is None and cset.sites.dtype != np.bool_
    check = haplotypes is not None and cset.polymorphic_only and not explicit
    if m == cand.size:
        sites = cand.copy()
        if check:
            sites = sites[_polymorphic(haplotypes, sites)]
            _require_polymorphic(sites.size, m, cset.n_causal, who)
    else:
        order = rng.choice(cand, size=m, replace=False)
        if check:
            order = _draw_polymorphic(haplotypes, cand, order, rng, m, cset.n_causal, who)
        sites = np.sort(order).astype(np.int64)
    m = sites.size
    sites.setflags(write=False)
    beta = standardized_draws(rng, m, cset.dist, cset.corr)
    out = {}
    for col, (label, comp) in enumerate(zip(cset.members, comps)):
        if comp.annotation is None:
            f = None
            b0 = beta[:, col] * frequency_scale(p0[sites], comp.alpha)
        else:
            f = declared_variance(comp, sites, p0, site_attrs, label)
            b0 = beta[:, col] * np.sqrt(f)
        b = calibration_factor(comp, label, sites, b0, p0, haplotypes, comp.alpha, f) * b0
        b.setflags(write=False)
        out[label] = (sites, b)
    return out


def explicit_effects(comp: GeneticComponent, label: str, p0: np.ndarray,
                     haplotypes=None) -> tuple[np.ndarray, np.ndarray]:
    """Sites and effects of a component with explicit ``effects`` (rescaled when ``var`` is set).

    A full-length vector makes its nonzero entries causal (restricted to a ``sites`` mask if
    given); a vector as long as an index array ``sites`` gives the effects at those sites.
    """
    n = p0.shape[0]
    e = np.asarray(comp.effects, dtype=np.float64)
    s = comp.sites
    if s is None or s.dtype == np.bool_:
        if e.shape != (n,):
            raise ValueError(f"{label}: explicit effects must have one entry per site ({n}), "
                             f"got {e.shape[0]} (or pair them with an index array sites=)")
        keep = e != 0
        if s is not None:
            if s.shape != (n,):
                raise ValueError(f"{label}: a sites mask must have shape ({n},)")
            keep &= s
        sites = np.flatnonzero(keep).astype(np.int64)
        b0 = e[sites]
    else:
        order = np.argsort(s, kind="stable")
        sites = s[order].astype(np.int64)
        if sites.size and sites[-1] >= n:
            raise ValueError(f"{label}: site index {sites[-1]} out of range for {n} sites")
        b0 = e[order]
    b = calibration_factor(comp, label, sites, b0, p0, haplotypes) * b0
    sites.setflags(write=False)
    b.setflags(write=False)
    return sites, b
