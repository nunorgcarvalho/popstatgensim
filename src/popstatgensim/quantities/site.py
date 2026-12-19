"""Site-level variables, index sets and statistics (integration design, section 3).

Two new units of variable join the individual and pair ones (`variables.UNITS`):

``genotype`` (individual and site)
    ``G``, ``x``, ``x_std`` (genotype, centered and standardized at the *reference* frequency
    ``p``), ``G_m``, ``G_p`` (the alleles by parent of origin), ``x_m``, ``x_p``, ``x_m_std``,
    ``x_p_std``. They are read with a role like any individual variable (``x_m[mother]``) and
    always with ``by=site``: ``var(x_m_std; by=site)``, ``slope(x_m ~ x_m[mother] + x_p[mother];
    by=site)``.
``site``
    Parameters: ``site`` (the index), ``p`` (the reference frequency, psgs's ``pop.p0``), ``q``,
    ``beta`` (the effect of ``g`` per centered genotype, psgw's ``beta_k``: psgs's per-allele
    ``b``), ``beta_std`` (``beta * sqrt(2 p q)``), ``is_causal`` (``beta != 0``). Cohort values:
    ``p_now`` (realized allele frequency), ``gamma``, ``gamma_m``, ``gamma_p`` (the allelic
    marginal effect size ``Cov[x_u, y] / Var[x_u]``, pooled over the two parents of origin or for
    one), ``D_gametic`` and ``D_nongametic`` (the diagonals ``D_kk`` and ``D_k/k``), their
    reduced forms ``D_gametic_beta`` and ``D_nongametic_beta`` (``sum_l beta_l D_kl`` and
    ``sum_l beta_l D_k/l``) and ``ld_score`` (``sum_k' r^2_kk'`` over every site).

``pair_site`` (pair and site)
    ``Theta_uv`` and ``IBS_uv`` (per pair and site; the letters ``u`` and ``v`` are enumerated over
    ``m`` and ``p`` by the request, `quantities.origins`). Used with ``by=site`` or inside
    ``sum_sites`` / ``mean_sites``, and only with ``pairs=``.

Site parameters also include ``delta`` (the sign of ``beta``). Site reductions: inside an
expression ``sum_sites(e)`` and ``mean_sites(e)`` reduce an individual-and-site expression over
the request's ``sites`` to a value per individual (or pair), streaming blocks (`reduce_sites`);
``x_m[mother]`` reads the parent's allele at the same site. ``each(expr; over=sites)`` returns
the value at every site. The functions ``kappa_theory`` (from the trait's effect distribution in
the spec) and ``kappa_realized`` (``kappa``, from the drawn effects) are the kurtosis of the
standardized effects.

Further variables are not site-level: ``g_perp`` (the segregation residual ``sum_k beta_k
x_perp_k``), the pair variable ``IBS`` (the IBS proportion), the individuals' ``h_m`` and ``h_p`` (the genetic value
carried by the maternal and the paternal haplotype, ``g = h_m + h_p``) and the pair variable ``A``
(genotypic similarity at the reference frequency over the chosen ``sites``).

Index sets
----------
``by=site``
    one value per site of ``sites`` for a statistic of individuals (or of pairs).
``over=units_and_sites``
    one value over every (unit, site) cell, for a statistic of individuals or pairs whose
    expression varies over sites as well (``slope(x_perp**2 ~ p*q*(1 - f_hat[mother]);
    over=units_and_sites)``): a regressor that varies only across sites, or only across units,
    is fitted once. Statistics: mean, var, sd, rms, cov, corr, sum, count, fraction, slope
    (any number of regressors). Sites stream in blocks; per-group moment sums are accumulated
    (`pooled_rows`), so nothing larger than one block of cells exists. The standard error is the
    delete-one-group jackknife (``jackknife``, default; ``none``). ``n_units`` is the number of
    cells. ``where`` selects cells; ``by`` is refused.
``over=sites``
    the units are the sites: ``sum(2*p*q*beta**2; over=sites, sites=causal)``. Only ``site``
    variables may appear. The standard error is ``exact`` when every variable is a parameter,
    ``none`` for cohort values, ``analytic`` when ``sites=sample(n)``.
``sites=all | causal | noncausal | polymorphic | sample(n) | [k, ...]``
    which sites; ``causal`` is the sites where the trait's ``g`` has an effect, ``sample(n)`` is
    a draw of sites keyed by ``seed_key``. Add a named mask with `site_mask`.

Conventions (integration design, section 1.3, decision V1)
----------------------------------------------------------
psgw standardizes with the reference frequency ``p_k`` over variants with ``p_k`` in ``(0, 1)``.
Here ``p`` is ``pop.p0``; ``G``-based variables are defined at every site, but ``x_std`` and
``A`` use only the sites with ``0 < p < 1`` (``x_std`` is 0 at the others; ``A`` averages over
the ``M`` that remain). `GenotypeView` instead standardizes with the in-sample frequency and
drops sites monomorphic in the sample; nothing here uses it. Covariances and variances over
individuals are population moments (denominator ``n``) around the cohort's own mean, so
``gamma`` is the slope of ordinary regression of ``y`` on an allele (centering does not change
it); ``p`` centering enters only ``x``, ``x_std`` and ``h``.

Materialization
---------------
Genotypes are decoded in blocks of at most `MAX_BLOCK_CELLS` cells. Site-by-site matrices are
never built by the algebra: they come as reduced forms (``D_*_beta``, ``ld_score``) or from the
function ``D_matrix`` on at most `MAX_MATRIX_ENTRIES` entries (use ``sites=sample(n)``).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..checks.core.records import Estimate
from ..core.errors import MissingDataError
from .grammar import role_paths
from .registry import quantity
from .statistics import MOMENT_STATISTICS, compute, compute_from_group_sums
from .variables import VARIABLES, resolve_individual, variable

__all__ = ["MAX_BLOCK_CELLS", "MAX_MATRIX_ENTRIES", "SITE_MASKS", "site_mask", "resolve_sites",
           "stratified_site_subsample", "effects", "carried_values"]

#: Largest number of cells (individuals x sites) of one decoded block.
MAX_BLOCK_CELLS = 2 ** 22
#: Largest site-by-site matrix a function will build (``D_matrix``).
MAX_MATRIX_ENTRIES = 40_000


# -- the source's genomes ----------------------------------------------------------------------

def _pop(ctx, what: str):
    if ctx.pop is None:
        raise MissingDataError(f"{what} needs genotypes: a bare Pedigree has none")
    return ctx.pop


def p0(ctx) -> np.ndarray:
    """The reference allele frequencies of every site (``pop.p0``)."""
    return np.asarray(_pop(ctx, "the reference frequency").p0, dtype=np.float64)


def effects(ctx, trait) -> tuple[np.ndarray, np.ndarray]:
    """``(sites, b)``: the per-allele effects of ``g`` of ``trait`` (sorted sites)."""
    from ..traits.truth import additive_effects

    t = ctx.trait(trait)
    return ctx.cached(("effects_g", t), lambda: additive_effects(_pop(ctx, "effects").architecture, t))


def _beta_full(ctx, trait) -> np.ndarray:
    t = ctx.trait(trait)

    def build():
        sites, b = effects(ctx, t)
        out = np.zeros(p0(ctx).size)
        out[sites] = b
        return out

    return ctx.population_column(("beta_full", t), build)


def _decode(ctx, ids: np.ndarray, sites: np.ndarray, what: str) -> np.ndarray:
    """``(n, w)`` dosages or ``(n, 2, w)`` alleles, as float64, of ``ids`` at ``sites``."""
    ids = np.asarray(ids, dtype=np.int64)
    pop = _pop(ctx, what)
    if ids.size == 0 or sites.size == 0:
        return np.zeros((ids.size, sites.size) if what == "genotypes" else (ids.size, 2, sites.size))
    pop.require_genotypes(ids, what)
    rd = ctx.cached(("reader", ids.tobytes()), lambda: pop.genome.reader(ids))
    out = rd.genotypes(sites) if what == "genotypes" else rd.haplotypes(sites)
    return out.astype(np.float64)


def _width(n_rows: int) -> int:
    return int(max(1, min(4096, MAX_BLOCK_CELLS // max(1, n_rows))))


def _stream(ctx, ids: np.ndarray, sites: np.ndarray, what: str):
    """Yield ``(slice into sites, block)`` over ``sites`` in blocks sized by `MAX_BLOCK_CELLS`."""
    w = _width(ids.size * (2 if what == "haplotypes" else 1))
    for a in range(0, sites.size, w):
        yield slice(a, a + w), _decode(ctx, ids, sites[a:a + w], what)


# -- site sets ---------------------------------------------------------------------------------

#: Named site masks: ``name -> fn(ctx, trait, options) -> (M,) bool``.
SITE_MASKS: dict[str, Callable] = {}


def site_mask(name: str):
    """Register a named mask of sites for ``sites=<name>`` (``fn(ctx, trait, options) -> bool (M,)``)."""
    def deco(fn):
        if name in SITE_MASKS:
            raise ValueError(f"site mask {name!r} is already registered")
        SITE_MASKS[name] = fn
        return fn
    return deco


@site_mask("all")
def _mask_all(ctx, trait, options):
    return np.ones(p0(ctx).size, dtype=bool)


@site_mask("causal")
def _mask_causal(ctx, trait, options):
    return _beta_full(ctx, trait) != 0


@site_mask("noncausal")
def _mask_noncausal(ctx, trait, options):
    return _beta_full(ctx, trait) == 0


@site_mask("polymorphic")
def _mask_polymorphic(ctx, trait, options):
    p = p0(ctx)
    return (p > 0) & (p < 1)


def is_sample(spec) -> bool:
    return isinstance(spec, str) and spec.startswith("sample(")


def stratified_site_subsample(ctx, sites: np.ndarray, max_sites: int, *,
                              seed_key: int = 0,
                              maf_edges: tuple[float, ...] = (0.0, 0.01, 0.05, 0.10, 0.20, 0.35, 0.5001)
                              ) -> np.ndarray:
    """Subsample ``sites`` down to at most ``max_sites`` stratified proportionally by
    ``(chromosome, MAF bin)`` using largest-remainder allocation and seeded sampling.

    Preserves chromosome proportions and the minor allele frequency spectrum so pooled
    ``by=site`` claims retain unbiased, low-variance estimates without iterating over every site.
    """
    sites = np.asarray(sites, dtype=np.int64)
    k_max = int(max_sites)
    if k_max < 1:
        raise ValueError(f"max_sites must be >= 1, got {max_sites}")
    if sites.size <= k_max:
        return sites
    p = p0(ctx)[sites]
    maf = np.minimum(p, 1.0 - p)
    edges = np.asarray(maf_edges, dtype=np.float64)
    maf_bin = np.clip(np.searchsorted(edges, maf, side="right") - 1, 0, edges.size - 2)
    pop = _pop(ctx, "stratified_site_subsample")
    chrom = np.asarray(pop.map.chrom, dtype=np.int64)[sites]
    n_maf = edges.size - 1
    strata = chrom * n_maf + maf_bin
    uniq, inv, cnts = np.unique(strata, return_inverse=True, return_counts=True)
    # Largest-remainder apportionment proportional to stratum sizes
    raw = k_max * (cnts.astype(np.float64) / float(sites.size))
    alloc = np.floor(raw).astype(np.int64)
    rem = int(k_max - alloc.sum())
    if rem > 0:
        order = np.argsort(-(raw - alloc), kind="stable")
        alloc[order[:rem]] += 1
    rng = ctx.stream("quantities:stratified_sites", int(seed_key))
    picked = []
    for s_idx in range(uniq.size):
        take_n = int(alloc[s_idx])
        if take_n <= 0:
            continue
        members = np.flatnonzero(inv == s_idx)
        if take_n >= members.size:
            picked.append(sites[members])
        else:
            sel = rng.choice(members, size=take_n, replace=False)
            picked.append(sites[sel])
    return np.sort(np.concatenate(picked)).astype(np.int64) if picked else np.zeros(0, dtype=np.int64)


def resolve_sites(ctx, trait, spec, options) -> np.ndarray:
    """The sorted global site indices a ``sites`` option names (default every site)."""
    spec = "all" if spec is None else spec
    key = ("sites", repr(spec), trait, int(options.get("seed_key", 0)))

    def build():
        M = p0(ctx).size
        if isinstance(spec, (list, tuple, np.ndarray)):
            idx = np.unique(np.asarray(spec, dtype=np.int64))
            if idx.size and (idx[0] < 0 or idx[-1] >= M):
                raise IndexError(f"site index out of range [0, {M})")
            return idx
        if is_sample(spec):
            n = int(spec[len("sample("):-1])
            if n > M:
                raise ValueError(f"sites={spec} asks for more sites than the {M} there are")
            rng = ctx.stream("quantities:sites", int(options.get("seed_key", 0)))
            return np.sort(rng.choice(M, size=n, replace=False)).astype(np.int64)
        if spec not in SITE_MASKS:
            raise ValueError(f"unknown sites {spec!r}: all, causal, noncausal, polymorphic, "
                             f"sample(n), a list of sites or a registered mask ({sorted(SITE_MASKS)})")
        t = trait if spec in ("causal", "noncausal") else None
        return np.flatnonzero(SITE_MASKS[spec](ctx, t, options)).astype(np.int64)

    return ctx.cached(key, build)


# -- genotype variables (individual and site) --------------------------------------------------

def _std(ctx, sites) -> tuple[np.ndarray, np.ndarray]:
    """``(p, 1/sqrt(2 p q))`` at ``sites``; the scale is 0 where ``p`` is not in (0, 1)."""
    p = p0(ctx)[sites]
    het = 2.0 * p * (1.0 - p)
    scale = np.divide(1.0, np.sqrt(het), out=np.zeros_like(het), where=het > 0)
    return p, scale


def _genotype(name, what, doc, centered=0, standardized=False, parent=None):
    """Register one genotype-level variable. ``centered`` is the number of reference
    frequencies subtracted (``G`` 0, an allele 1, a genotype 2 in ``x``)."""
    def fn(ctx, trait, ids, sites, options):
        raw = _decode(ctx, ids, sites, what)
        if what == "haplotypes":
            raw = raw[:, parent, :]
        out = raw
        p, scale = _std(ctx, sites)
        if centered:
            out = out - centered * p
        if standardized:
            out = out * scale
        return out

    fn.__doc__ = doc
    variable(name, unit="genotype", needs=("haplotypes" if what == "haplotypes" else "genotypes",))(fn)


_genotype("G", "genotypes", "The genotype: the alternate-allele count (0, 1, 2).")
_genotype("x", "genotypes", "The genotype centered at the reference frequency, ``G - 2 p``.", centered=2)
_genotype("x_std", "genotypes", "``x / sqrt(2 p q)`` at the reference frequency (0 where p is not in "
          "(0, 1)); psgw's standardized genotype.", centered=2, standardized=True)
_genotype("G_m", "haplotypes", "The maternal allele (0 or 1).", parent=0)
_genotype("G_p", "haplotypes", "The paternal allele (0 or 1).", parent=1)
_genotype("x_m", "haplotypes", "The maternal allele centered at the reference frequency, ``G_m - p``.",
          centered=1, parent=0)
_genotype("x_p", "haplotypes", "The paternal allele centered at the reference frequency, ``G_p - p``.",
          centered=1, parent=1)
_genotype("x_m_std", "haplotypes", "``x_m / sqrt(2 p q)``.", centered=1, standardized=True, parent=0)
_genotype("x_p_std", "haplotypes", "``x_p / sqrt(2 p q)``.", centered=1, standardized=True, parent=1)


# -- transmission accessors as genotype variables (quantities.transmission) -------------------------

def _transmission_variable(name: str, acc, needs: tuple[str, ...]):
    def fn(ctx, trait, ids, sites, options):
        pop = _pop(ctx, name)
        store = pop.genome
        base = int(options.get("base_generation") or 0)
        ids = np.asarray(ids, dtype=np.int64)
        out = np.full((ids.size, sites.size), np.nan)
        ok = store.generation_of(ids) > 0 if name != "f_site" else np.ones(ids.size, dtype=bool)
        if ok.any():
            pop.require_genotypes(ids[ok], name)
            if name != "f_site":
                mo, fa = store.parents(ids[ok])
                pop.require_genotypes(np.concatenate([mo, fa]), f"{name} (the parents' genotypes)")
            out[ok] = np.asarray(acc(store, ids[ok], sites, base), dtype=np.float64)
        return out                                     # NaN rows (founders) never reach a statistic

    reads_parents = name != "f_site"
    fn.__doc__ = (f"Per-site ``{name}`` in psgw's coding (see `quantities.transmission`)."
                  + (" It reads the parents: individuals without recorded parents (the founders) "
                     "are left out of a statistic that reads it, as with ``v[mother]``."
                     if reads_parents else ""))
    variable(name, unit="genotype", needs=needs, parents=reads_parents)(fn)


def _register_transmission() -> None:
    from .transmission import SITE_ACCESSORS

    for name, acc in SITE_ACCESSORS.items():
        _transmission_variable(name, acc, ("origin",) if name == "f_site" else ("transmission",))


_register_transmission()


# -- individual variables: the value carried by each haplotype -----------------------------------

def carried_values(ctx, trait, ids) -> np.ndarray:
    """``(n, 2)``: ``h_m`` and ``h_p``, ``sum_k beta_k (G_k^(u) - p_k)`` over the sites of ``g``."""
    ids = np.asarray(ids, dtype=np.int64)
    t = ctx.trait(trait)

    def build():
        sites, b = effects(ctx, t)
        p = p0(ctx)[sites]
        h = np.zeros((ids.size, 2))
        for sl, hap in _stream(ctx, ids, sites, "haplotypes"):
            h += np.einsum("nuw,w->nu", hap - p[sl], b[sl])
        return h

    return ctx.cached(("h", t, ids.tobytes()), build)


@variable("h_m", needs=("haplotypes", "effects"), per_trait=True)
def _var_h_m(ctx, trait, ids, options):
    """The genetic value carried by the maternal haplotype: ``g = h_m + h_p``."""
    return carried_values(ctx, trait, ids)[:, 0]


@variable("h_p", needs=("haplotypes", "effects"), per_trait=True)
def _var_h_p(ctx, trait, ids, options):
    """The genetic value carried by the paternal haplotype: ``g = h_m + h_p``."""
    return carried_values(ctx, trait, ids)[:, 1]


def _cached_g_perp(ctx, pop, t: str, sel: np.ndarray, mo: np.ndarray,
                   fa: np.ndarray) -> np.ndarray | None:
    """``g_add[sel] - 0.5 * (g_add[mo] + g_add[fa])`` from stored ``g_add`` when every
    additive component is unpinned, stored and finite on ``sel``, ``mo``, ``fa``."""
    from ..traits.components.base import parse_ref
    from ..traits.truth import additive_parts

    if ctx.values is None or ctx.architecture is None:
        return None
    parts = additive_parts(ctx.architecture, t)
    if not parts:
        return np.zeros(sel.size, dtype=np.float64)
    for ref in parts:
        tr, comp = parse_ref(ref)
        if getattr(ctx.architecture.component(ref), "pin", False):
            return None
        if not ctx.values.has(tr, comp):
            return None
    if not getattr(pop, "_pending_trait_gens", None):
        from .variables import _g_add

        ga = _g_add(ctx, t)
        val = ga[sel] - 0.5 * (ga[mo] + ga[fa])
        return val if np.isfinite(val).all() else None
    u = np.unique(np.concatenate([sel, mo, fa]))
    ga_u = np.zeros(u.size, dtype=np.float64)
    for ref, w in parts.items():
        tr, comp = parse_ref(ref)
        ga_u += w * ctx.values.get(tr, comp, individuals=u)
    if not np.isfinite(ga_u).all():
        return None
    return (ga_u[np.searchsorted(u, sel)]
            - 0.5 * (ga_u[np.searchsorted(u, mo)] + ga_u[np.searchsorted(u, fa)]))


@variable("g_perp", needs=("transmission", "effects"), per_trait=True, parents=True)
def _var_g_perp(ctx, trait, ids, options):
    """The genetic segregation residual ``g^perp_i = sum_k beta_k x^perp_ik`` (design 3.2): what
    the individual's additive genetic value has beyond the parents' average,
    ``g_add - g_add[mother]/2 - g_add[father]/2``. Individuals without both parents recorded are
    left out of a statistic that reads it, as with ``v[mother]``."""
    from .transmission import SITE_ACCESSORS

    ids = np.asarray(ids, dtype=np.int64)
    t = ctx.trait(trait)
    pop = _pop(ctx, "g_perp")
    store = pop.genome
    out = np.full(ids.size, np.nan)
    ok = store.generation_of(ids) > 0
    if not ok.any():
        return out
    sel = ids[ok]
    mo, fa = store.parents(sel)
    fast = _cached_g_perp(ctx, pop, t, sel, mo, fa)
    if fast is not None:
        out[ok] = fast
        return out
    sites, b = effects(ctx, t)
    if sites.size:
        pop.require_genotypes(np.concatenate([sel, mo, fa]), "g_perp (the parents' genotypes)")
        acc = np.zeros(sel.size)
        w = _width(2 * sel.size)
        for a0 in range(0, sites.size, w):
            sb = sites[a0:a0 + w]
            acc += np.asarray(SITE_ACCESSORS["x_perp"](store, sel, sb), dtype=np.float64) @ b[a0:a0 + w]
        out[ok] = acc
    else:
        out[ok] = 0.0
    return out


# -- the pair variable A -----------------------------------------------------------------------

@variable("A", unit="pair", needs=("genotypes",))
def _var_A(ctx, a, b, relation, options):
    """Genotypic similarity ``A_ij = (1/M) sum_k x_std_ik x_std_jk`` at the reference frequency,
    over the ``sites`` option (default all) that have ``p`` in (0, 1) (``M`` of them)."""
    trait = options.get("trait")
    sites = resolve_sites(ctx, trait, options.get("sites"), options)
    p = p0(ctx)[sites]
    sites = sites[(p > 0) & (p < 1)]
    if sites.size == 0:
        raise ValueError("A: no site with a reference frequency in (0, 1) among the chosen sites")

    def build():
        u = np.unique(np.concatenate([a, b]))
        ia, ib = np.searchsorted(u, a), np.searchsorted(u, b)
        out = np.zeros(a.size)
        w = max(1, min(_width(u.size), MAX_BLOCK_CELLS // max(1, a.size)))
        for s0 in range(0, sites.size, w):
            sb = sites[s0:s0 + w]
            pb, scale = _std(ctx, sb)
            X = (_decode(ctx, u, sb, "genotypes") - 2.0 * pb) * scale
            out += np.einsum("ij,ij->i", X[ia], X[ib])
        return out / sites.size

    return ctx.cached(("A", a.tobytes(), b.tobytes(), sites.tobytes()), build)


def _origin_letters(options, name: str) -> tuple[int, int]:
    o = options.get("_origin") or {}
    if "u" not in o or "v" not in o:
        raise ValueError(f"{name} carries the origin letters u and v: use it in a request, which "
                         "enumerates them over m and p (quantities.origins)")
    return ("m", "p").index(o["u"]), ("m", "p").index(o["v"])


@variable("Theta_uv", unit="pair_site", needs=("origin",), origin=("u", "v"))
def _pair_site_theta(ctx, a, b, sites, options):
    """``Theta^{(uv)}_{ijk}``: 1 where the ``u``-side allele of ``i`` and the ``v``-side allele of
    ``j`` are IBD at the site (since the founders, or since ``base_generation``), else 0. The
    letters ``u`` and ``v`` are enumerated over ``m`` and ``p`` by the request (labels
    ``origin_u`` and ``origin_v``); its site average is ``Theta_mm`` ... ``Theta_pp``."""
    from .transmission import allele_origin, mz_alias

    u, v = _origin_letters(options, "Theta_uv")
    pop = _pop(ctx, "Theta_uv")
    pop.require_genotypes(np.concatenate([a, b]), "kinship from genomes")
    uid, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    inv = inv.reshape(-1)
    base = int(options.get("base_generation") or 0)
    o = allele_origin(pop.genome, uid, sites, base, mz_alias(ctx, base))
    return (o[inv[:a.size], u] == o[inv[a.size:], v]).astype(np.float64)


@variable("IBS_uv", unit="pair_site", needs=("haplotypes",), origin=("u", "v"))
def _pair_site_ibs(ctx, a, b, sites, options):
    """Identity by state of the ``u``-side allele of ``i`` and the ``v``-side allele of ``j`` at
    the site: 1 where the two alleles are equal, else 0 (psgw ``IBS(G^(u)_ik, G^(v)_jk)``). The
    letters ``u`` and ``v`` are enumerated over ``m`` and ``p`` by the request."""
    u, v = _origin_letters(options, "IBS_uv")
    ha = _decode(ctx, a, sites, "haplotypes")
    hb = _decode(ctx, b, sites, "haplotypes")
    return (ha[:, u, :] == hb[:, v, :]).astype(np.float64)


@variable("IBS", unit="pair", needs=("genotypes",))
def _var_IBS(ctx, a, b, relation, options):
    """The IBS proportion ``(1/4M) sum_k sum_{u,v} IBS(G^(u)_ik, G^(v)_jk)``: the fraction of the
    four allele pairs per site that are identical in state, averaged over the ``sites`` option
    (default all, ``M`` of them; monomorphic sites included). Computed from dosages in blocks of
    sites: the matches at a site number ``G_i G_j + (2 - G_i)(2 - G_j)``."""
    trait = options.get("trait")
    sites = resolve_sites(ctx, trait, options.get("sites"), options)
    if sites.size == 0:
        raise ValueError("IBS: no sites")

    def build():
        u = np.unique(np.concatenate([a, b]))
        ia, ib = np.searchsorted(u, a), np.searchsorted(u, b)
        out = np.zeros(a.size)
        w = max(1, min(_width(u.size), MAX_BLOCK_CELLS // max(1, a.size)))
        for s0 in range(0, sites.size, w):
            G = _decode(ctx, u, sites[s0:s0 + w], "genotypes")
            Ga, Gb = G[ia], G[ib]
            out += (Ga * Gb + (2.0 - Ga) * (2.0 - Gb)).sum(axis=1)
        return out / (4.0 * sites.size)

    return ctx.cached(("IBS", a.tobytes(), b.tobytes(), sites.tobytes()), build)


# -- site variables ------------------------------------------------------------------------------

@variable("site", unit="site", exact=True)
def _site_index(ctx, trait, sites, options):
    """The global index of the site."""
    return sites.astype(np.float64)


@variable("p", unit="site", exact=True)
def _site_p(ctx, trait, sites, options):
    """The reference allele frequency ``p_k`` (``pop.p0``, the founder model's root frequency)."""
    return p0(ctx)[sites]


@variable("q", unit="site", exact=True)
def _site_q(ctx, trait, sites, options):
    """``1 - p``."""
    return 1.0 - p0(ctx)[sites]


@variable("beta", unit="site", needs=("effects",), exact=True, per_trait=True)
def _site_beta(ctx, trait, sites, options):
    """The effect of ``g`` per centered genotype, psgw's ``beta_k`` (0 at non-causal sites)."""
    return _beta_full(ctx, trait)[sites]


@variable("beta_std", unit="site", needs=("effects",), exact=True, per_trait=True)
def _site_beta_std(ctx, trait, sites, options):
    """``beta sqrt(2 p q)`` at the reference frequency, psgw's standardized effect."""
    p = p0(ctx)[sites]
    return _beta_full(ctx, trait)[sites] * np.sqrt(2.0 * p * (1.0 - p))


@variable("is_causal", unit="site", needs=("effects",), exact=True, per_trait=True)
def _site_is_causal(ctx, trait, sites, options):
    """1 where ``beta`` is not 0, else 0."""
    return (_beta_full(ctx, trait)[sites] != 0).astype(np.float64)


@variable("delta", unit="site", needs=("effects",), exact=True, per_trait=True)
def _site_delta(ctx, trait, sites, options):
    """The sign of ``beta``: 1, -1, or 0 at a non-causal site (psgw ``\\delta_k``)."""
    return np.sign(_beta_full(ctx, trait)[sites])


def _cohort_site(name, *, needs, per_trait=False, doc):
    """Register a cohort-level site variable, cached per (trait, sites) on the context."""
    def deco(fn):
        def wrapped(ctx, trait, sites, options):
            return ctx.cached(("site_var", name, trait, sites.tobytes()),
                              lambda: fn(ctx, trait, sites, options))

        wrapped.__doc__ = doc
        variable(name, unit="site", needs=needs, per_trait=per_trait)(wrapped)
        return fn
    return deco


@_cohort_site("p_now", needs=("genotypes",), doc="The allele frequency realized in the cohort.")
def _p_now(ctx, trait, sites, options):
    ids = ctx.ids
    if ids.size == 0:
        raise ValueError("p_now needs a non-empty cohort")
    out = np.empty(sites.size)
    for sl, g in _stream(ctx, ids, sites, "genotypes"):
        out[sl] = g.sum(axis=0) / (2.0 * ids.size)
    return out


def _centered(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=0)


def _alleles_pass(ctx, trait, sites, kind: str, options) -> np.ndarray:
    """One pass over the cohort's haplotypes at ``sites`` computing ``kind`` (see below)."""
    ids = ctx.ids
    n = ids.size
    if n == 0:
        raise ValueError("this variable needs a non-empty cohort")
    h = hc = None
    if kind in ("D_gametic_beta", "D_nongametic_beta"):
        h = carried_values(ctx, trait, ids)
        hc = h - h.mean(axis=0)
    y = None
    if kind.startswith("gamma"):
        y = resolve_individual(ctx, "y", ctx.trait(trait), ids, options)
        y = y - y.mean()
    out = np.empty(sites.size)
    for sl, hap in _stream(ctx, ids, sites, "haplotypes"):
        mc, pc = _centered(hap[:, 0, :]), _centered(hap[:, 1, :])
        if kind == "D_gametic":
            out[sl] = 0.5 * ((mc * mc).mean(0) + (pc * pc).mean(0))
        elif kind == "D_nongametic":
            out[sl] = (mc * pc).mean(0)
        elif kind == "D_gametic_beta":
            out[sl] = 0.5 * ((mc * hc[:, :1]).mean(0) + (pc * hc[:, 1:]).mean(0))
        elif kind == "D_nongametic_beta":
            out[sl] = 0.5 * ((mc * hc[:, 1:]).mean(0) + (pc * hc[:, :1]).mean(0))
        else:
            cov_m, cov_p = (mc * y[:, None]).mean(0), (pc * y[:, None]).mean(0)
            var_m, var_p = (mc * mc).mean(0), (pc * pc).mean(0)
            num, den = {"gamma": (cov_m + cov_p, var_m + var_p), "gamma_m": (cov_m, var_m),
                        "gamma_p": (cov_p, var_p)}[kind]
            out[sl] = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
    return out


for _name, _needs, _traited, _doc in (
        ("D_gametic", ("haplotypes",), False,
         "Gametic disequilibrium on the diagonal, ``D_kk = Var[x^(u)_k]`` (averaged over u)."),
        ("D_nongametic", ("haplotypes",), False,
         "Hardy-Weinberg (non-gametic) disequilibrium on the diagonal, ``D_k/k = Cov[x^(m)_k, x^(p)_k]``."),
        ("D_gametic_beta", ("haplotypes", "effects"), True,
         "Reduced gametic form ``sum_l beta_l D_kl = Cov[x^(u)_k, h_u]`` (averaged over u)."),
        ("D_nongametic_beta", ("haplotypes", "effects"), True,
         "Reduced non-gametic form ``sum_l beta_l D_k/l``: ``Cov[x_m_k, h_p]`` and ``Cov[x_p_k, h_m]`` "
         "averaged (the two are equal under exchangeability of m and p)."),
        ("gamma", ("haplotypes", "values"), True,
         "Allelic marginal effect size, ``Cov[x^(u)_k, y] / Var[x^(u)_k]`` pooled over u: "
         "``(Cov_m + Cov_p) / (Var_m + Var_p)`` (NaN where the allele does not vary)."),
        ("gamma_m", ("haplotypes", "values"), True, "``gamma`` of the maternal allele alone."),
        ("gamma_p", ("haplotypes", "values"), True, "``gamma`` of the paternal allele alone.")):
    def _make(kind):
        def fn(ctx, trait, sites, options):
            return _alleles_pass(ctx, trait, sites, kind, options)
        return fn
    _cohort_site(_name, needs=_needs, per_trait=_traited, doc=_doc)(_make(_name))


def _ld_rows(ctx, rows: np.ndarray) -> np.ndarray:
    """``sum_k' r^2_kk'`` for each site ``k`` in ``rows`` over every site ``k'``, with ``r`` the
    correlation of dosages over the cohort (sites that do not vary contribute 0)."""
    ids = ctx.ids
    n = ids.size
    if n < 2:
        raise ValueError("ld_score needs at least two individuals")
    M = p0(ctx).size
    allsites = np.arange(M, dtype=np.int64)
    mean, sd = np.empty(M), np.empty(M)
    for sl, g in _stream(ctx, ids, allsites, "genotypes"):
        mean[sl], sd[sl] = g.mean(axis=0), g.std(axis=0)

    def z(block, sl):
        c = block - mean[sl]
        return np.divide(c, sd[sl], out=np.zeros_like(c), where=sd[sl] > 0)

    out = np.zeros(rows.size)
    wr = max(1, min(rows.size, MAX_BLOCK_CELLS // max(1, n)))
    for r0 in range(0, rows.size, wr):
        rb = rows[r0:r0 + wr]
        Zr = z(_decode(ctx, ids, rb, "genotypes"), rb)
        for sl, g in _stream(ctx, ids, allsites, "genotypes"):
            R = Zr.T @ z(g, sl) / n
            out[r0:r0 + wr] += (R * R).sum(axis=1)
    return out


@_cohort_site("ld_score", needs=("genotypes",),
              doc="The LD score ``sum_k' Corr[x_k, x_k']^2`` over every site (the site itself "
                  "included), from the cohort's dosages; the rows are the chosen ``sites``.")
def _ld_score(ctx, trait, sites, options):
    return _ld_rows(ctx, sites)


# -- registered functions ----------------------------------------------------------------------

@quantity("M_e", needs=("effects",))
def effective_n_variants(ctx, args, *, trait=None):
    """``(sum beta_std^2)^2 / sum beta_std^4`` over the causal sites of ``g`` (psgw ``eq:Me-def``),
    standardized at the reference frequencies: a ratio of two sums, so not one statistic."""
    from .evaluate import evaluate

    extra = {} if trait is None else {"trait": trait}
    reqs = [{"stat": "sum", "args": [f"beta_std**{k}"], "over": "sites", "sites": "causal", **extra}
            for k in (2, 4)]
    s2, s4 = evaluate(ctx.pop, None, reqs, context=ctx)
    value = s2.value ** 2 / s4.value if s4.value else math.nan
    return Estimate(float(value), 0.0, "exact", s2.n_units)


@quantity("kappa_theory", needs=(), dimensionless=True)
def effect_kurtosis_theory(ctx, args, *, trait=None):
    """The theoretical kurtosis of the trait's effect distribution (psgw ``\\kappa``), read from the
    spec: 3 for normal effects, 6 for Laplace, ``3 sum w v^2 / (sum w v)^2`` for a mixture, 1 for
    equal effects. It reads no draw, so it is one number per population and does not change with a
    redraw of the effects. The trait must have exactly one additive component with drawn effects
    (the kurtosis of a sum of components depends on their weights and correlations: use
    ``kappa_realized``). The realized kurtosis of the drawn effects is ``kappa_realized``."""
    from ..traits.effects import effect_distribution_kurtosis
    from ..traits.truth import additive_parts

    t = ctx.trait(trait)
    parts = additive_parts(ctx.architecture, t)
    if len(parts) != 1:
        raise ValueError(f"kappa_theory: trait {t!r} has {len(parts)} additive components; the "
                         "theoretical kurtosis is defined for one (use kappa_realized)")
    label = next(iter(parts))
    comp = ctx.architecture.component(label)
    if comp.effects is not None:
        raise ValueError(f"kappa_theory: the effects of {label} are explicit, not drawn from a "
                         "distribution (use kappa_realized)")
    return Estimate(effect_distribution_kurtosis(comp.dist), 0.0, "exact", int(ctx.ids.size))


@quantity("kappa_realized", needs=("effects",), dimensionless=True)
@quantity("kappa", needs=("effects",), dimensionless=True)
def effect_kurtosis(ctx, args, *, sites="causal", seed_key=0, trait=None):
    """The realized kurtosis of the standardized effect sizes (psgw ``\\kappa``; ``kappa`` is kept as
    the other name of ``kappa_realized``, and ``kappa_theory`` is the spec's value):
    ``E[beta_std^4] / E[beta_std^2]^2`` over the chosen ``sites`` (default the causal sites of
    ``g``), standardized at the reference frequencies, the moments taken about 0 as in the
    definition ``kappa = E[beta~^4] / sigma_beta^4``. It is 3 for normal effects, and
    ``kappa = M / M_e`` over the same sites."""
    s = resolve_sites(ctx, trait, sites, {"seed_key": seed_key})
    p = p0(ctx)[s]
    bs = _beta_full(ctx, trait)[s] * np.sqrt(2.0 * p * (1.0 - p))
    m2 = float(np.mean(bs ** 2)) if bs.size else 0.0
    value = float(np.mean(bs ** 4)) / m2 ** 2 if m2 > 0 else math.nan
    return Estimate(value, None if is_sample(sites) else 0.0,
                    "none" if is_sample(sites) else "exact", int(s.size))


def _ld_hutchinson(ctx, rows: np.ndarray, n_probes: int = 100,
                   seed_key: int = 0) -> tuple[float, float, np.ndarray]:
    """Hutchinson randomized trace estimator for ``mean_ld_score`` over ``rows`` against all sites.

    Uses ``n_probes`` independent Rademacher probes ``V in {-1, +1}^{M x B}`` in two O(n M B)
    streaming passes without ever forming an M x M matrix:
    ``U = Z @ V`` (n x B), then ``W_S = (Z_S.T @ U) / n`` (|S| x B), giving per-probe estimates
    ``ell_bar^(b) = mean_k W_{k,b}^2`` (unbiased for ``(1/|S|) sum_{k in S} sum_{k'} r^2_{kk'}``).
    Returns ``(mean_ld_score, se_mc, per_site_est)``.
    """
    ids = ctx.ids
    n = ids.size
    if n < 2:
        raise ValueError("ld_score needs at least two individuals")
    B = int(n_probes)
    if B < 2:
        raise ValueError(f"n_probes must be >= 2 for Hutchinson LD score, got {n_probes}")
    M = p0(ctx).size
    if rows.size == 0 or M == 0:
        return float("nan"), float("nan"), np.zeros(rows.size, dtype=np.float64)
    rng = ctx.stream("quantities:hutchinson_ld", int(seed_key))
    allsites = np.arange(M, dtype=np.int64)
    # Pass 1: stream all M sites in blocks, standardize each block in place, accumulate U = Z @ V
    U = np.zeros((n, B), dtype=np.float64)
    for sl, g in _stream(ctx, ids, allsites, "genotypes"):
        mu = g.mean(axis=0)
        sd = g.std(axis=0)
        c = g - mu
        Z = np.divide(c, sd, out=np.zeros_like(c), where=sd > 0)
        # Draw Rademacher block V_b in {-1.0, +1.0}
        w_blk = Z.shape[1]
        V_b = np.where(rng.integers(0, 2, size=(w_blk, B)), 1.0, -1.0)
        U += Z @ V_b
    # Pass 2: stream target rows, compute W_r = (Z_r.T @ U) / n, accumulate probe totals & per-site
    probe_sums = np.zeros(B, dtype=np.float64)
    per_site = np.empty(rows.size, dtype=np.float64)
    wr = max(1, min(rows.size, MAX_BLOCK_CELLS // max(1, n)))
    inv_n = 1.0 / float(n)
    for r0 in range(0, rows.size, wr):
        rb = rows[r0:r0 + wr]
        g = _decode(ctx, ids, rb, "genotypes")
        mu = g.mean(axis=0)
        sd = g.std(axis=0)
        c = g - mu
        Zr = np.divide(c, sd, out=np.zeros_like(c), where=sd > 0)
        W = (Zr.T @ U) * inv_n
        W2 = W * W
        probe_sums += W2.sum(axis=0)
        per_site[r0:r0 + wr] = W2.mean(axis=1)
    probe_means = probe_sums / float(rows.size)
    est = float(probe_means.mean())
    se = float(probe_means.std(ddof=1) / math.sqrt(B))
    return est, se, per_site


@quantity("mean_ld_score", needs=("genotypes",), cost="heavy")
def mean_ld_score(ctx, args, *, sites=None, seed_key=0, trait=None,
                  ld_method="exact", n_probes=100):
    """The mean LD score ``(1/M) sum_k sum_k' Corr[x_k, x_k']^2`` over all pairs of sites
    (psgw ``\\bar\\ell``, inventory G12), where ``k`` runs over ``sites`` (default all; with
    ``sites=sample(n)`` an unbiased estimate of the genome-wide value) and ``k'`` over every
    site. Realized correlations: each ``r^2`` carries the usual 1/n bias.

    Pass ``ld_method="hutchinson"`` (with ``n_probes=100``) for an O(n M B) unbiased
    randomized Hutchinson trace estimator (~1% Monte Carlo SE) with its Monte Carlo SE.
    """
    s = resolve_sites(ctx, trait, sites, {"seed_key": seed_key})
    if ld_method == "exact":
        ell = ctx.cached(("site_var", "ld_score", None, s.tobytes()), lambda: _ld_rows(ctx, s))
        return Estimate(float(ell.mean()), None, "none", int(ctx.ids.size))
    if ld_method == "hutchinson":
        est, se, _ = _ld_hutchinson(ctx, s, n_probes=int(n_probes), seed_key=int(seed_key))
        return Estimate(est, se, "analytic", int(ctx.ids.size))
    raise ValueError(f"unknown ld_method {ld_method!r}; use 'exact' or 'hutchinson'")


@quantity("D_matrix", needs=("haplotypes",), index="site_pair")
def d_matrix(ctx, args, *, kind="gametic", sites=None, seed_key=0, trait=None):
    """The disequilibrium matrix on ``sites``: ``kind=gametic`` is ``D_kl = Cov[x^(u)_k, x^(u)_l]``
    (averaged over u), ``kind=nongametic`` is ``D_k/l`` (``Cov[x_m_k, x_p_l]`` and
    ``Cov[x_p_k, x_m_l]`` averaged; their equality is exchangeability of m and p). One entry per
    pair ``k <= l`` labeled ``"k,l"`` (global site indices). Refuses to build more than
    `MAX_MATRIX_ENTRIES` entries: use ``sites=sample(n)`` or the reduced forms ``D_*_beta``."""
    if kind not in ("gametic", "nongametic"):
        raise ValueError(f"kind is gametic or nongametic, got {kind!r}")
    s = resolve_sites(ctx, trait, sites, {"seed_key": seed_key})
    if s.size * s.size > MAX_MATRIX_ENTRIES:
        raise ValueError(f"D_matrix on {s.size} sites would build {s.size * s.size} entries, over the "
                         f"limit of {MAX_MATRIX_ENTRIES}: use sites=sample(n) or a reduced form "
                         "(D_gametic_beta, D_nongametic_beta)")
    ids = ctx.ids
    n = ids.size
    hap = _decode(ctx, ids, s, "haplotypes")
    mc, pc = _centered(hap[:, 0, :]), _centered(hap[:, 1, :])
    if kind == "gametic":
        D = 0.5 * (mc.T @ mc + pc.T @ pc) / n
    else:
        C = mc.T @ pc / n
        D = 0.5 * (C + C.T)
    return {f"{s[k]},{s[l]}": Estimate(float(D[k, l]), None, "none", int(n))
            for k in range(s.size) for l in range(k, s.size)}


# -- statistics over sites -----------------------------------------------------------------------

def _site_refs_value(ctx, ref, sites, opts, cache):
    """Values of the site variable ``ref`` at ``sites`` (computed once per request)."""
    v = VARIABLES.get(ref.name)
    if v is None or v.unit != "site":
        raise ValueError(f"{ref.text()}: over=sites takes site variables only "
                         f"({', '.join(n for n, x in VARIABLES.items() if x.unit == 'site')})")
    if ref.role is not None:
        raise ValueError(f"{ref.text()}: site variables have no role")
    trait = ref.trait if ref.trait is not None else opts.get("trait")
    t = ctx.trait(trait) if v.per_trait else None
    key = (ref.name, t)
    if key not in cache:
        cache[key] = np.asarray(v.fn(ctx, t, sites, opts), dtype=np.float64)
    return cache[key]


def over_sites(ctx, stat, args, where, by, opts, out_labels, p):
    """Statistic ``stat`` of site-level expressions with the sites as units (``over=sites``).

    Returns ``(levels, rows)``: the index levels and ``(labels, Estimate)`` rows."""
    if opts["over"] != "sites":
        raise ValueError(f"over is 'sites', got {opts['over']!r}")
    for k in ("pairs", "members", "symmetrize", "n_pairs", "depth"):
        if k in opts:
            raise ValueError(f"option {k!r} does not apply to over=sites")
    sites = resolve_sites(ctx, opts.get("trait"), opts.get("sites"), opts)
    if opts.get("max_sites") is not None:
        sites = stratified_site_subsample(ctx, sites, int(opts["max_sites"]),
                                          seed_key=int(opts.get("seed_key", 0)))
    m = sites.size
    cache: dict = {}

    def res(ref):
        return _site_refs_value(ctx, ref, sites, opts, cache)

    if stat == "each":
        return _each_over_sites(ctx, args[0], where, by, opts, sites, res)

    Z = (np.column_stack([np.broadcast_to(a.evaluate(res), (m,)) for a in args])
         if args else np.zeros((m, 0)))
    keep = np.ones(m, dtype=bool) if where is None else np.broadcast_to(where.evaluate(res), (m,)) != 0
    refs = [r for e in (*args, *[x for x in (where, by) if x is not None]) for r in e.refs]
    if "se" in opts:
        method = opts["se"]
    elif is_sample(opts.get("sites")):
        method = "analytic"
    elif refs and all(VARIABLES[r.name].exact for r in refs):
        method = "exact"
    else:
        method = "none"
    if by is not None:
        by_vals = np.broadcast_to(by.evaluate(res), (m,))
        groups = [(_label(v), keep & (by_vals == v)) for v in np.unique(by_vals[keep])]
    else:
        groups = [(None, keep)]
    rows = []
    for label, sel in groups:
        vals, ses, meth, G = compute(stat, Z[sel], se_method=method, p=p)
        for k in range(vals.size):
            lab = ((label,) if by is not None else ()) + ((out_labels[k],) if out_labels else ())
            rows.append((lab, Estimate(float(vals[k]), float(ses[k]), meth, int(sel.sum()), G)))
    return ([by.text] if by is not None else []) + (["coefficient"] if out_labels else []), rows


def _each_over_sites(ctx, arg, where, by, opts, sites, res):
    """``each(expr; over=sites)``: the expression's value at every chosen site, one row per
    site labeled by its global index (level ``site``); ``se`` is 0 for parameters, absent for
    cohort values. ``where`` drops sites; ``by`` is refused (a value per site is not grouped)."""
    if by is not None:
        raise ValueError("each returns one value per unit: by= does not apply")
    m = sites.size
    vals = np.broadcast_to(arg.evaluate(res), (m,))
    keep = np.ones(m, dtype=bool) if where is None else np.broadcast_to(where.evaluate(res), (m,)) != 0
    refs = arg.refs
    exact = "se" not in opts and bool(refs) and all(VARIABLES[r.name].exact for r in refs)
    if "se" in opts and opts["se"] not in ("exact", "none"):
        raise ValueError("each is a value per site: se is exact or none")
    method = opts["se"] if "se" in opts else ("exact" if exact else "none")
    se = 0.0 if method == "exact" else math.nan
    rows = [((int(sites[k]),), Estimate(float(vals[k]), se, method, 1, None))
            for k in np.flatnonzero(keep)]
    return ["site"], rows


def _label(x):
    return int(x) if float(x).is_integer() else float(x)


def _ids_of(frame, ref):
    """The individuals a role of a reference reads, for the rows of ``frame``."""
    if frame.units.kind == "pair":
        paths = role_paths(ref.role)
        if len(paths) != 1 or paths[0][0] not in ("i", "j"):
            raise ValueError(f"in a pair statistic {ref.text()} needs a role: [i] or [j], or a "
                             "relative of one (mother(i))")
        return frame.roles[".".join(paths[0])]
    if ref.role in ("i", "j"):
        raise ValueError(f"{ref.text()}: roles i and j need pairs=<relation>")
    if ref.role is not None and ("," in ref.role or ref.role in ("u", "v")):
        raise ValueError(f"{ref.text()}: an individual-and-site variable is read at one role "
                         "(x_m[mother], x[mother(mother)]); u and v need a request that "
                         "enumerates the origins (x_u)")
    return frame.roles[ref.role]


def _block_resolver(ctx, frame, sites, a0, w, opts, full):
    """A resolver of variable references over the block ``sites[a0:a0 + w]`` for the rows of
    ``frame``: arrays that broadcast to ``(n_rows, w)``. Individual-and-site variables are read
    at the reference's role (``x_m[mother]`` is the mother's allele at the same site), site
    variables are ``(1, w)`` and individual variables ``(n_rows, 1)``. ``full`` caches the site
    variables over every site of the request."""
    sb = sites[a0:a0 + w]
    trait_opt = opts.get("trait")
    blk: dict = {}

    def res(ref):
        if ref in blk:
            return blk[ref]
        v = VARIABLES.get(ref.name)
        tr = ref.trait if ref.trait is not None else trait_opt
        if v is not None and v.unit == "genotype":
            t = ctx.trait(tr) if v.per_trait else None
            out = np.asarray(v.fn(ctx, t, _ids_of(frame, ref), sb, opts), dtype=np.float64)
        elif v is not None and v.unit == "pair_site":
            if frame.units.kind != "pair":
                raise ValueError(f"{ref.text()} is a pair-and-site variable: it needs "
                                 "pairs=<relation>")
            if ref.role is not None:
                raise ValueError(f"{ref.text()}: a pair-and-site variable takes no role")
            out = np.asarray(v.fn(ctx, frame.A, frame.B, sb, opts), dtype=np.float64)
        elif v is not None and v.unit == "site":
            if ref.role is not None:
                raise ValueError(f"{ref.text()}: site variables have no role")
            out = _site_refs_value(ctx, ref, sites, opts, full)[a0:a0 + w][None, :]
        else:
            out = np.asarray(frame.resolve(ref), dtype=np.float64)[:, None]
        blk[ref] = out
        return out

    return res


def reduce_sites(ctx, frame, kind, inner, opts):
    """``sum_sites(inner)`` / ``mean_sites(inner)`` (``kind`` ``"sum"`` or ``"mean"``) for the
    rows of ``frame``: the expression ``inner`` evaluated over blocks of the request's ``sites``
    and summed over them, so that no more than one block of ``n_rows x sites`` cells exists at a
    time (`MAX_BLOCK_CELLS`). Returns ``(n_rows,)``."""
    n = frame.n_rows
    sites = resolve_sites(ctx, opts.get("trait"), opts.get("sites"), opts)
    if sites.size == 0:
        raise ValueError(f"{kind}_sites over no sites")
    full = frame.cache.setdefault("__site_values__", {})
    W = _width(n * (2 if frame.units.kind == "pair" else 1))
    acc = np.zeros(n)
    for a0 in range(0, sites.size, W):
        w = min(W, sites.size - a0)
        res = _block_resolver(ctx, frame, sites, a0, w, opts, full)
        acc += np.broadcast_to(inner.evaluate(res), (n, w)).sum(axis=1)
    if kind == "mean":
        acc /= sites.size
    if np.isnan(acc).any():
        raise MissingDataError(f"{kind}_sites({inner.text}) is undefined for "
                               f"{int(np.isnan(acc).sum())} of the units (individuals without "
                               "recorded parents?)")
    return acc


def by_site_rows(ctx, frame, stat, args, where, refs, opts, method, p, out_labels, prefix):
    """Statistic ``stat`` of a frame's rows (individuals or pairs) once per site of ``sites``.

    ``frame`` is the evaluator's built frame (rows, roles, jackknife groups); returns the
    ``(labels, Estimate)`` rows, the site's global index being the label at the ``site`` level.
    If ``opts["max_sites"]`` is set and fewer than ``sites.size``, sites are subsampled via
    `stratified_site_subsample` (proportional across chromosomes and MAF bins)."""
    n = frame.n_rows
    sites = resolve_sites(ctx, opts.get("trait"), opts.get("sites"), opts)
    if opts.get("max_sites") is not None:
        sites = stratified_site_subsample(ctx, sites, int(opts["max_sites"]),
                                          seed_key=int(opts.get("seed_key", 0)))
    full: dict = {}

    def reduce(kind, inner):
        return reduce_sites(ctx, frame, kind, inner, opts)[:, None]

    rows = []
    # without `where` every site keeps every row, so n_units and jackknife group codes are the
    # same at every site: precompute both once outside the per-site loop
    n_all = int(np.unique(frame.unit_id).size) if where is None else None
    all_group_codes = None
    gi_all = None
    G_all = 0
    if method == "jackknife":
        _, gi_all = np.unique(frame.groups, return_inverse=True)
        gi_all = gi_all.reshape(-1)
        G_all = int(gi_all.max()) + 1 if n else 0
        n_g_all = (np.bincount(gi_all, minlength=G_all).astype(np.float64) if G_all >= 2
                   else np.zeros(G_all, dtype=np.float64))
        all_group_codes = (gi_all, G_all, n_g_all)
    for a0 in range(0, sites.size, _width(n)):
        sb = sites[a0:a0 + _width(n)]
        w = sb.size
        res = _block_resolver(ctx, frame, sites, a0, w, opts, full)
        Zs = [np.broadcast_to(a.evaluate(res, reduce), (n, w)) for a in args]
        keep = (None if where is None
                else np.broadcast_to(where.evaluate(res, reduce), (n, w)) != 0)
        for j in range(w):
            if keep is None:
                Zj = np.column_stack([z[:, j] for z in Zs]) if Zs else np.zeros((n, 0))
                vals, ses, meth, G = compute(stat, Zj, se_method=method, p=p,
                                             group_codes=all_group_codes)
                n_units = n_all
            else:
                sel = keep[:, j]
                n_sel = int(sel.sum())
                Zj = np.column_stack([z[sel, j] for z in Zs]) if Zs else np.zeros((n_sel, 0))
                gc = None
                if method == "jackknife":
                    if n_sel == n:
                        gc = all_group_codes
                    elif n_sel * 4 >= G_all and G_all > 0:
                        g_sub = gi_all[sel]
                        ng = np.bincount(g_sub, minlength=G_all)
                        present = ng > 0
                        G_s = int(present.sum())
                        if G_s == G_all:
                            gc = (g_sub, G_all, ng.astype(np.float64))
                        elif G_s >= 2:
                            remap = np.empty(G_all, dtype=np.intp)
                            remap[present] = np.arange(G_s, dtype=np.intp)
                            gc = (remap[g_sub], G_s, ng[present].astype(np.float64))
                        else:
                            gc = (np.zeros(n_sel, dtype=np.intp), G_s, ng[present].astype(np.float64))
                vals, ses, meth, G = compute(stat, Zj, se_method=method,
                                             groups=None if gc is not None else frame.groups[sel],
                                             p=p, group_codes=gc)
                n_units = int(np.unique(frame.unit_id[sel]).size)
            if frame.doubled and stat in ("count", "sum"):
                vals, ses = vals / 2.0, ses / 2.0
            for k in range(vals.size):
                lab = prefix + (int(sb[j]),) + ((out_labels[k],) if out_labels else ())
                rows.append((lab, Estimate(float(vals[k]), float(ses[k]), meth, n_units, G)))
    return rows


#: Value of ``over`` that asks for one statistic over every (unit, site) cell.
POOLED = "units_and_sites"


def pooled_rows(ctx, frame, stat, args, where, opts, method, out_labels, prefix):
    """Statistic ``stat`` over every (unit, site) cell of a frame's rows and the request's sites
    (``over=units_and_sites``): one value, not one per site.

    The cells are never held at once. Sites stream in blocks of at most `MAX_BLOCK_CELLS`
    cells; from each block, the sums of the columns (deviations from a fixed shift, for
    numerical stability), of their cross products and the cell counts are added to per-group
    totals (the frame's jackknife groups: the couple a person is born to). The value comes from
    the totals; the standard error is the delete-one-group jackknife from the same totals, so
    the dependence of cells within a person, between linked sites and between relatives is
    respected. ``where`` selects cells. Returns the ``(labels, Estimate)`` rows; ``n_units``
    is the number of cells (pairs times sites for a pair statistic, each pair once)."""
    if stat not in MOMENT_STATISTICS:
        raise ValueError(f"{stat} is not available over units_and_sites; pooled statistics are "
                         f"{list(MOMENT_STATISTICS)}")
    if method not in ("jackknife", "none"):
        raise ValueError(f"over=units_and_sites has se=jackknife (the default) or none, not "
                         f"{method!r}: cells of one person or family are not independent, so "
                         "there is no analytic error")
    n = frame.n_rows
    sites = resolve_sites(ctx, opts.get("trait"), opts.get("sites"), opts)
    if sites.size == 0:
        raise ValueError("over=units_and_sites over no sites")
    k = len(args)
    _, gi = np.unique(frame.groups, return_inverse=True)
    gi = gi.reshape(-1)
    G = int(gi.max()) + 1 if n else 0
    n_g, s_g, S_g = np.zeros(G), np.zeros((G, k)), np.zeros((G, k, k))
    shift = np.zeros(k)
    have_shift = False
    full: dict = {}
    W = _width(n * (2 if frame.units.kind == "pair" else 1))

    def reduce(kind, inner):
        return reduce_sites(ctx, frame, kind, inner, opts)[:, None]

    transform = stat in ("fraction", "count") and k > 0
    for a0 in range(0, sites.size, W):
        w = min(W, sites.size - a0)
        res = _block_resolver(ctx, frame, sites, a0, w, opts, full)
        keep = (np.ones((n, w), dtype=bool) if where is None
                else np.broadcast_to(where.evaluate(res, reduce), (n, w)) != 0)
        if not keep.any():
            continue
        Z = []
        for a in args:
            z = np.broadcast_to(a.evaluate(res, reduce), (n, w))
            if np.isnan(z[keep]).any():
                raise MissingDataError(f"{a.text} is undefined for some cells "
                                       "(individuals without recorded parents?)")
            z = (z != 0).astype(np.float64) if transform else z.astype(np.float64)
            if not have_shift:
                shift[len(Z)] = z[keep].mean()
            Z.append(np.where(keep, z - shift[len(Z)], 0.0))
        have_shift = True
        kf = keep.astype(np.float64)
        n_g += np.bincount(gi, weights=kf.sum(axis=1), minlength=G)
        for a in range(k):
            s_g[:, a] += np.bincount(gi, weights=Z[a].sum(axis=1), minlength=G)
            for b in range(a, k):
                r = np.bincount(gi, weights=np.einsum("nw,nw->n", Z[a], Z[b]), minlength=G)
                S_g[:, a, b] += r
                if b != a:
                    S_g[:, b, a] += r
    vals, ses, meth, G_out = compute_from_group_sums(stat, n_g, s_g, S_g, shift, se_method=method)
    cells = n_g.sum()
    if frame.doubled:
        cells /= 2.0
        if stat in ("count", "sum"):
            vals, ses = vals / 2.0, ses / 2.0              # each pair once, both orders averaged
    rows = []
    for j in range(vals.size):
        lab = prefix + ((out_labels[j],) if out_labels else ())
        rows.append((lab, Estimate(float(vals[j]), float(ses[j]), meth, int(round(cells)), G_out)))
    return rows
