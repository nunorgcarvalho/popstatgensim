"""Registered functions: quantities the algebra cannot express (integration design, section 3.7).

A registered function is requested by name like a statistic, with options as keywords::

    M_e(; trait=y)
    hw_departure(; trait=y)
    drift

It is ``fn(ctx, args, **options)`` returning an `Estimate`, or a dict ``label -> Estimate``
(the measurement is then indexed by ``index``). ``cost="heavy"`` marks estimators (section 3.7;
`quantities.estimators` registers them, as ``estimator.<name>``, with ``rows=True``).

The functions below are those the assortative-mating bundle (`quantities.bundles.am_quantities`)
needs and that are site-level sums over the effects of ``g``; they are expected to become
algebra once site-level variables exist (``sum(beta_std**4; over=sites)``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..checks.core.records import Estimate

__all__ = ["Function", "FUNCTIONS", "quantity", "function_names"]


@dataclass(frozen=True)
class Function:
    name: str
    fn: Callable
    units: str = "cohort"
    needs: tuple[str, ...] = ()
    cost: str = "light"
    index: str = "component"
    doc: str = ""
    rows: bool = False
    records: tuple[str, ...] = ()


#: Every registered function, by name.
FUNCTIONS: dict[str, Function] = {}


def quantity(name: str, *, units: str = "cohort", needs: tuple[str, ...] = (),
             cost: str = "light", index: str = "component", rows: bool = False,
             records: tuple[str, ...] = ()):
    """Register a function quantity (see the module notes). ``rows=True`` marks an estimator:
    ``fn(ctx, args, **options)`` returns an `EstimateResult`, which becomes one measurement row
    per estimate (`quantities.estimators`); ``records`` names the arguments that hold record
    names."""
    if cost not in ("light", "heavy"):
        raise ValueError("cost is 'light' or 'heavy'")

    def deco(fn: Callable) -> Callable:
        if name in FUNCTIONS:
            raise ValueError(f"quantity {name!r} is already registered")
        FUNCTIONS[name] = Function(name, fn, units, tuple(needs), cost, index,
                                   (fn.__doc__ or "").strip(), rows, tuple(records))
        return fn

    return deco


def function_names() -> list[str]:
    return list(FUNCTIONS)


# -- site-level sums over the effects of g -----------------------------------------------------

def _effects(ctx, trait):
    from ..traits.truth import additive_effects

    t = ctx.trait(trait)
    return ctx.cached(("effects_g", t), lambda: additive_effects(ctx.pop.architecture, t))


def _beta_std(ctx, trait) -> np.ndarray:
    sites, b = _effects(ctx, trait)
    p0 = ctx.pop.p0
    return b * np.sqrt(2.0 * p0[sites] * (1.0 - p0[sites]))


def _freq_all(ctx) -> np.ndarray:
    from ..cohort.genotypes import GenotypeView

    ctx.pop.require_genotypes(ctx.ids, "allele frequencies")
    return ctx.cached(("freq_all",), lambda: np.asarray(GenotypeView(ctx.pop.genome, ctx.ids).freq))


def _exact(v: float, n: int | None = None) -> Estimate:
    return Estimate(value=float(v), se=0.0, se_method="exact", n_units=n)


@quantity("genic_V_A", needs=("values", "effects"))
def genic_V_A(ctx, args, *, trait=None, freq="p0"):
    """``sum_j 2 p_j (1 - p_j) b_j^2`` over ``g``'s causal sites, at the reference frequencies
    (``freq=p0``: the variance under random mating and linkage equilibrium) or at the cohort's
    (``freq=now``; the gap is allele-frequency drift)."""
    sites, b = _effects(ctx, trait)
    if freq == "p0":
        p = ctx.pop.p0[sites]
        return _exact(float((2.0 * p * (1.0 - p)) @ (b * b)), int(sites.size))
    if freq != "now":
        raise ValueError(f"freq is p0 or now, got {freq!r}")
    if ("freq_all",) in ctx._local:
        p = ctx._local[("freq_all",)][sites]
    else:
        from ..cohort.genotypes import GenotypeView

        ctx.pop.require_genotypes(ctx.ids, "allele frequencies")
        p = GenotypeView(ctx.pop.genome, ctx.ids, sites).freq if sites.size else np.zeros(0)
    return Estimate(float((2.0 * p * (1.0 - p)) @ (b * b)), None, "none", int(ctx.ids.size))


@quantity("M_e", needs=("effects",))
def effective_n_variants(ctx, args, *, trait=None):
    """``(sum beta^2)^2 / sum beta^4`` of the standardized effects of ``g`` (psgw ``eq:Me-def``),
    standardized at the reference frequencies."""
    from ..theory import am as am_theory

    beta = _beta_std(ctx, trait)
    return _exact(am_theory.effective_n_variants(beta), int(beta.size))


@quantity("sum_beta4", needs=("effects",))
def sum_beta4(ctx, args, *, trait=None):
    """``sum beta^4`` of the standardized effects of ``g``."""
    beta = _beta_std(ctx, trait)
    return _exact(float(np.sum(beta ** 4)), int(beta.size))


@quantity("hw_departure", needs=("haplotypes", "effects"), index="component")
def hw_departure(ctx, args, *, trait=None, block: int = 4096):
    """Gametic-phase covariance at ``g``'s causal sites: ``sum_beta2_a = sum_k b_k^2
    Cov(h_mk, h_pk)`` (the drag term of ``eq:VA-eq-exact``), and the mean and largest
    ``|a_kk|``, ``a_kk = Cov(h_mk, h_pk) / (2 p0_k (1 - p0_k))``. Decodes haplotypes in blocks."""
    sites, b = _effects(ctx, trait)
    store, ind, p0 = ctx.pop.genome, ctx.ids, ctx.pop.p0
    ctx.pop.require_genotypes(ind, "haplotypes")
    cov = np.empty(sites.size)
    for a in range(0, sites.size, block):
        h = store.haplotypes(ind, sites[a:a + block]).astype(np.float64)
        h0 = h[:, 0, :] - h[:, 0, :].mean(axis=0)
        h1 = h[:, 1, :] - h[:, 1, :].mean(axis=0)
        cov[a:a + block] = (h0 * h1).mean(axis=0)
    het = 2.0 * p0[sites] * (1.0 - p0[sites])
    a_kk = np.divide(cov, het, out=np.zeros_like(cov), where=het > 0)
    n = int(sites.size)
    if n == 0:
        vals = (0.0, math.nan, math.nan)
    else:
        vals = (float((b * b) @ cov), float(a_kk.mean()), float(np.abs(a_kk).max()))
    return {k: Estimate(v, None, "none", n)
            for k, v in zip(("sum_beta2_a", "mean_a_kk", "max_abs_a_kk"), vals)}


@quantity("drift", needs=("genotypes",), index="component")
def drift(ctx, args):
    """Allele-frequency drift of the cohort relative to the reference frequencies ``p0`` over
    all sites: ``rel_dhet`` (signed relative change in mean heterozygosity), ``mean_het_now``,
    ``mean_het_base``, ``mean_abs_dp``, ``max_abs_dp``, ``mean_rel_dp``, ``max_rel_dp``,
    ``mean_rel_dsd``, ``max_rel_dsd`` (relative change of each site's genotype SD), ``n_lost``,
    ``n_lost_base``, ``M``."""
    freq, p0 = _freq_all(ctx), ctx.pop.p0
    d_abs = np.abs(freq - p0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_rel = np.where(p0 > 0, d_abs / p0, np.nan)
        sd_now = np.sqrt(2.0 * freq * (1.0 - freq))
        sd_base = np.sqrt(2.0 * p0 * (1.0 - p0))
        sd_rel = np.where(sd_base > 0, np.abs(sd_now - sd_base) / sd_base, np.nan)
    het_now = float(np.mean(2.0 * freq * (1.0 - freq)))
    het_base = float(np.mean(2.0 * p0 * (1.0 - p0)))

    def nanstat(fn, x):
        x = x[np.isfinite(x)]
        return float(fn(x)) if x.size else math.nan

    out = {
        "rel_dhet": het_now / het_base - 1.0 if het_base > 0 else math.nan,
        "mean_het_now": het_now,
        "mean_het_base": het_base,
        "mean_abs_dp": float(d_abs.mean()),
        "max_abs_dp": float(d_abs.max()),
        "mean_rel_dp": nanstat(np.mean, d_rel),
        "max_rel_dp": nanstat(np.max, d_rel),
        "mean_rel_dsd": nanstat(np.mean, sd_rel),
        "max_rel_dsd": nanstat(np.max, sd_rel),
        "n_lost": int(np.sum((freq == 0) | (freq == 1))),
        "n_lost_base": int(np.sum((p0 == 0) | (p0 == 1))),
        "M": int(p0.size),
    }
    return {k: Estimate(v, None, "none", int(ctx.ids.size)) for k, v in out.items()}
