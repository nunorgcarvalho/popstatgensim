"""Transmission and IBD in the writeup's coding (integration design section 3.2; inventory G2,
G7, G9).

Conventions (psgw, section 1.3 of the writeup)
----------------------------------------------
- ``u`` is the side, ``m`` (maternal, haplotype 0) or ``p`` (paternal, haplotype 1). For an
  individual ``i``, ``x^{(u)}_{ik}`` is its ``u``-side allele at site ``k`` and ``u(i)`` its parent
  on that side (mother for ``u = m``).
- **Transmission indicator** ``T^{(u)}_{ik}``: 1 if the parent ``u(i)`` passed on its *maternal*
  haplotype's allele, 0 if its *paternal* one, so
  ``x^{(u)}_{ik} = T x^{(m)}_{u(i),k} + (1 - T) x^{(p)}_{u(i),k}``. psgs records the *strand*
  copied (0 = the parent's maternal haplotype), hence ``T = 1 - strand``.
- **Segregation residual** ``x^{perp(u)}_{ik} = x^{(u)}_{ik} - x_{u(i),k}/2
  = (T - 1/2)(x^{(m)}_{u(i),k} - x^{(p)}_{u(i),k})``; ``x^perp = x^{perp(m)} + x^{perp(p)}``.
- **Untransmitted allele** ``x^{untr(u)}_{ik} = x_{u(i),k} - x^{(u)}_{ik}``: the allele of
  parent ``u(i)`` that was not passed on to ``i``.
- **Baseline** ``t_F`` (``baseline=``): two alleles are IBD when they copy the same allele of
  generation ``t_F`` (they *recently coalesce*, writeup section 1.3). ``baseline=0`` (the
  default) is IBD since the founders, which is what the genome layer's mosaics give; a larger
  baseline is found by following the transmission records back to that generation. An allele of
  an individual in generation ``<= t_F`` is its own baseline allele.
- **Kinship** ``Theta^{(uv)}_{ijk} = IBD(x^{(u)}_{ik}, x^{(v)}_{jk})`` per site; the **site
  average** ``Theta_ij = (1/4M) sum_k sum_{u,v} Theta^{(uv)}_{ijk}`` averages over *variants*,
  not over centimorgans: it differs from ``MosaicStore.ibd_sharing(...).kinship``, which is
  weighted by genetic length. ``Theta_ii = (1 + f_i)/2``. ``f_{ik} = Theta^{(mp)}_{iik}`` and
  ``f_i`` is its site average.

What is registered here
-----------------------
Algebra variables (usable now): individual ``f`` (realized inbreeding); pair ``Theta``, ``pi``,
``Theta_mm``, ``Theta_mp``, ``Theta_pm``, ``Theta_pp`` (site averages over all sites; the
baseline is the request's ``base_generation=`` option, the same one ``Theta_hat`` reads, so
``mean(Theta - Theta_hat; pairs=full_siblings, base_generation=2)`` compares like with like).

Registered functions (site-level summaries; the algebra has no site index yet): ``T_mean``,
``T_mismatch``, ``x_perp_var``, ``x_perp_corr``, ``x_untr_mean`` and ``N_e``, with options
``n_sites`` (a random sample of sites; default all, at most ``MAX_SITES``) and ``seed_key``.

Site-level accessors, the building blocks for the site-level variables of the quantity API, are
`SITE_ACCESSORS` (name -> ``fn(store, ids, sites, baseline) -> (n, m)``) for ``T_m``, ``T_p``,
``x_perp_m``, ``x_perp_p``, ``x_perp``, ``x_untr_m``, ``x_untr_p`` and ``f_site``, and
`theta_uv` for ``Theta_uv``. ``ids`` of ``T_*``, ``x_perp*`` and ``x_untr*`` must have parents
recorded (not founders).

Effective population size ``N_e``
---------------------------------
The writeup defines ``E[IBD(x^{(u)}_{ik}, x^{(v)}_{jk})] = 1/(2 N_e)`` for ``i != j`` (section
1.3). The estimator is ``N_e = 1 / (2 P)`` where ``P`` is the realized IBD probability between a
random allele of one and a random allele of another member of a single generation: the mean of
``Theta^{(uv)}_{ijk}`` over **all** ordered pairs of distinct members of the cohort, the four side
pairs and ``n_sites`` random sites, with the baseline ``t_F`` the parents' generation by default
(``baseline=`` overrides it; a deeper baseline accumulates more than one generation of
coalescence, so ``P`` grows and ``N_e`` falls, as the definition says it must). All pairs are
counted at once from the baseline-allele labels: at a site, an allele is IBD with every other
allele that carries its label, so ``P`` costs one sort per site, ``O(n log n)``, not ``O(n^2)``.
Under random mating with a constant census size ``N`` and Poisson offspring numbers it is close
to ``N``; a deterministic offspring number gives more than ``N`` (about ``2N`` for monogamous
pairs with two offspring each). Its standard error is the delta method on that of ``P``, which is
a U-statistic over the members: ``2 sd(r_i) / sqrt(n)``, with ``r_i`` member ``i``'s mean IBD
probability with the others (``se_method = analytic``).

Which ``N_e`` a claim needs: the writeup's IBD is since its baseline ``t_F`` (the founders in a
simulation, ``baseline=0``), and its ``E[f_i] = 1/(2 N_e)`` (Random-mates-unrelated) reads ``N_e``
in the *parents'* generation of ``i``. The default (one generation of coalescence) is the
classical drift ``N_e``; it equals the writeup's only when ``t_F`` is the generation before the
one measured. ``n_pairs=<int>`` samples that many random ordered pairs instead (the estimator
before all pairs were counted); at a large census size few sampled pairs are related, and the
estimate is then very noisy or infinite.
"""

from __future__ import annotations

import numpy as np

from ..checks.core.records import Estimate
from ..core.errors import MissingDataError
from .registry import quantity
from .variables import variable

__all__ = ["SITE_ACCESSORS", "MAX_SITES", "allele_origin", "transmission_indicator", "ibd_member_rows",
           "segregation_residual", "untransmitted", "theta_uv", "theta_site_average", "f_site",
           "realized_f"]

#: Largest number of sites a function reads when ``n_sites`` is not given.
MAX_SITES = 20000
#: Cap on the number of array elements of one decoded block (bounds temporary memory).
_BLOCK_ELEMENTS = 1 << 23


# -- sites -------------------------------------------------------------------------------------

def _site_index(store, sites=None) -> np.ndarray:
    """Sorted int64 site indices of ``sites`` (None = all, a slice, or an index array)."""
    m = store.n_sites
    if sites is None:
        return np.arange(m, dtype=np.int64)
    if isinstance(sites, slice):
        return np.arange(m, dtype=np.int64)[sites]
    idx = np.asarray(sites, dtype=np.int64)
    if idx.ndim != 1 or (idx.size and (idx.min() < 0 or idx.max() >= m or np.any(np.diff(idx) < 0))):
        raise ValueError("sites must be None, a slice or a sorted 1-D index array in range")
    return idx


def _blocks(idx: np.ndarray, per_site: int):
    """Chunks of ``idx`` with at most ``_BLOCK_ELEMENTS / per_site`` sites each."""
    width = max(1, _BLOCK_ELEMENTS // max(1, per_site))
    for a in range(0, idx.size, width):
        yield idx[a:a + width]


def _ids(store, ids) -> np.ndarray:
    return store._as_individuals(ids)


# -- transmission ------------------------------------------------------------------------------

def _strand_at(store, g: int, gam: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Strand copied by gamete ``gam[e]`` of generation ``g`` at site ``cols[e]`` (flat arrays)."""
    try:
        rec = store.transmission(g)
    except ValueError as err:
        raise MissingDataError(f"{err}: IBD needs a mosaic store, a dense store built with "
                               "track_origin=True, or the transmission records of the "
                               "generations between the baseline and the cohort") from err
    if store.map.unlinked:
        bits = np.asarray(rec.strand_bits)
        return ((bits[gam, cols >> 3] >> (7 - (cols & 7))) & 1).astype(np.uint8)
    uq, pos = np.unique(gam, return_inverse=True)
    sub = rec.take(uq)
    reps = np.repeat(np.arange(uq.size, dtype=np.int64), sub.n_switches)
    shift = np.int64(1) << 32
    keys = reps * shift + sub.switches.astype(np.int64)
    ticks = np.asarray(store.map.ticks, dtype=np.int64)[cols]
    count = np.searchsorted(keys, pos.astype(np.int64) * shift + ticks, side="right") \
        - sub.offsets[pos]
    return ((sub.start[pos].astype(np.int64) + count) & 1).astype(np.uint8)


def _require_parents(store, ids: np.ndarray) -> None:
    if ids.size and np.any(store.generation_of(ids) == 0):
        raise ValueError("founders have no parents recorded: transmission is defined from "
                         "generation 1")


def transmission_indicator(store, ids, sites=None) -> np.ndarray:
    """``(n, 2, m)`` uint8 ``T``: ``T[:, 0]`` is ``T_m`` (the maternal gamete) and ``T[:, 1]``
    is ``T_p``. ``T = 1 - strand`` (the parent's maternal haplotype was copied)."""
    ids = _ids(store, ids)
    _require_parents(store, ids)
    idx = _site_index(store, sites)
    n, m = ids.size, idx.size
    out = np.empty((n, 2, m), dtype=np.uint8)
    gens = store.generation_of(ids)
    for g in np.unique(gens):
        rows = np.flatnonzero(gens == g)
        start = store.generation_slices[int(g)].start
        gam = (2 * (ids[rows] - start))[:, None] + np.arange(2)             # (k, 2)
        for block, c0 in zip(_blocks(idx, rows.size * 2),
                             range(0, m, max(1, _BLOCK_ELEMENTS // max(1, rows.size * 2)))):
            w = block.size
            gg = np.repeat(gam.reshape(-1), w)
            cc = np.tile(block, gam.size)
            s = _strand_at(store, int(g), gg, cc).reshape(rows.size, 2, w)
            out[rows, :, c0:c0 + w] = 1 - s
    return out


def _parent_haplotypes(store, ids: np.ndarray, idx: np.ndarray):
    """Haplotypes of the mother and of the father: two ``(n, 2, m)`` arrays."""
    mo, fa = store.parents(ids)
    return store.haplotypes(mo, idx), store.haplotypes(fa, idx)


def _own_and_parents(store, ids, sites):
    """(T, own haplotypes, parental haplotypes by side) on ``sites``; ``(n, 2, m)`` arrays."""
    ids = _ids(store, ids)
    _require_parents(store, ids)
    idx = _site_index(store, sites)
    own = store.haplotypes(ids, idx)
    hm, hf = _parent_haplotypes(store, ids, idx)
    return ids, idx, own, (hm, hf)


def segregation_residual(store, ids, sites=None) -> np.ndarray:
    """``(n, 2, m)`` float64 ``x^{perp(u)}_{ik} = x^{(u)}_{ik} - x_{u(i),k}/2`` (``[:, 0]`` for
    ``u = m``). Equal to ``(T - 1/2)(x^{(m)}_{u(i),k} - x^{(p)}_{u(i),k})``."""
    ids, idx, own, par = _own_and_parents(store, ids, sites)
    out = np.empty(own.shape, dtype=np.float64)
    for u in range(2):
        out[:, u] = own[:, u] - 0.5 * par[u].sum(axis=1, dtype=np.int64)
    return out


def untransmitted(store, ids, sites=None) -> np.ndarray:
    """``(n, 2, m)`` uint8 untransmitted allele of the mother (``[:, 0]``) and the father."""
    ids, idx, own, par = _own_and_parents(store, ids, sites)
    out = np.empty(own.shape, dtype=np.uint8)
    for u in range(2):
        out[:, u] = par[u].sum(axis=1, dtype=np.int64) - own[:, u]
    return out


# -- IBD with a baseline -----------------------------------------------------------------------

def allele_origin(store, ids, sites=None, baseline: int = 0, alias=None) -> np.ndarray:
    """``(n, 2, m)`` int64 code of the baseline allele each haplotype copies.

    For ``baseline = 0`` it is the founder haplotype (`GenomeStore.origin`; a dense store built
    without ``track_origin`` follows the records instead, which must still be kept). For a later
    baseline it is ``2 * j + h``: haplotype ``h`` of the individual ``j`` of generation
    ``baseline`` that is copied (found by following the transmission records back); a haplotype
    of an individual in generation ``<= baseline`` is its own, ``2 * i + h``.

    ``alias`` (optional, `population.Pedigree.mz_alias`) maps each individual to the one whose
    genome it carries: a haplotype that stops at a second identical twin of a generation
    ``<= baseline`` gets its co-twin's code, so the two twins' alleles are IBD, as their one
    genome is. Without it, identical twins at or before the baseline count as unrelated.
    """
    ids = _ids(store, ids)
    idx = _site_index(store, sites)
    baseline = int(baseline or 0)
    if baseline < 0:
        raise ValueError("baseline is a generation index >= 0")
    if baseline == 0 and getattr(store, "track_origin", True):
        return store.origin(ids, idx).astype(np.int64)
    n, m = ids.size, idx.size
    ind = np.broadcast_to(ids[:, None, None], (n, 2, m)).copy()
    hap = np.broadcast_to(np.arange(2, dtype=np.int64)[None, :, None], (n, 2, m)).copy()
    site_pos = np.broadcast_to(idx[None, None, :], (n, 2, m))
    while True:
        gen = store.generation_of(ind.reshape(-1)).reshape(ind.shape)
        active = gen > baseline
        if not active.any():
            break
        for g in np.unique(gen[active]):
            sel = active & (gen == g)
            start = store.generation_slices[int(g)].start
            cur, h = ind[sel], hap[sel]
            strand = _strand_at(store, int(g), 2 * (cur - start) + h, site_pos[sel])
            mo, fa = store.parents(cur)
            ind[sel] = np.where(h == 0, mo, fa)
            hap[sel] = strand
    if alias is not None:
        ind = np.asarray(alias, dtype=np.int64)[ind]
    return 2 * ind + hap


def _pair_counts(store, a: np.ndarray, b: np.ndarray, idx: np.ndarray, baseline: int,
                 alias=None) -> np.ndarray:
    """``(k, 4)`` number of sites at which the (m,m), (m,p), (p,m), (p,p) allele pairs of
    ``(a[e], b[e])`` are IBD."""
    k = a.size
    out = np.zeros((k, 4), dtype=np.float64)
    if k == 0 or idx.size == 0:
        return out
    uid, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    ia, ib = inv[:k], inv[k:]
    for block in _blocks(idx, 2 * k + 2 * uid.size):
        o = allele_origin(store, uid, block, baseline, alias)
        oa, ob = o[ia], o[ib]
        for u in range(2):
            for v in range(2):
                out[:, 2 * u + v] += (oa[:, u] == ob[:, v]).sum(axis=1)
    return out


def theta_uv(store, a, b, sites=None, baseline: int = 0, alias=None) -> np.ndarray:
    """``(k, 2, 2, m)`` bool ``Theta^{(uv)}_{ijk}`` for the pairs ``(a[e], b[e])`` (global
    indices; may be equal): whether the ``u``-side allele of ``a`` and the ``v``-side allele of
    ``b`` are IBD at each site (``[:, 0, 1]`` is maternal of ``a`` with paternal of ``b``).
    ``alias``: identical twins (`allele_origin`)."""
    a, b = _ids(store, a), _ids(store, b)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same length")
    idx = _site_index(store, sites)
    uid, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    o = allele_origin(store, uid, idx, baseline, alias)
    oa, ob = o[inv[:a.size]], o[inv[a.size:]]
    return oa[:, :, None, :] == ob[:, None, :, :]


def theta_site_average(store, a, b, sites=None, baseline: int = 0, alias=None) -> np.ndarray:
    """``(k, 4)`` site-averaged ``Theta^{(uv)}_{ij}`` (columns mm, mp, pm, pp); the kinship
    ``Theta_ij`` is the row mean. ``alias``: identical twins (`allele_origin`)."""
    a, b = _ids(store, a), _ids(store, b)
    idx = _site_index(store, sites)
    if idx.size == 0:
        raise ValueError("no sites")
    return _pair_counts(store, a, b, idx, int(baseline or 0), alias) / idx.size


def f_site(store, ids, sites=None, baseline: int = 0) -> np.ndarray:
    """``(n, m)`` uint8 ``f_{ik} = Theta^{(mp)}_{iik}``: whether the two alleles of ``i`` at
    site ``k`` are IBD (copy the same baseline allele)."""
    ids = _ids(store, ids)
    o = allele_origin(store, ids, sites, baseline)
    return (o[:, 0] == o[:, 1]).astype(np.uint8)


def realized_f(store, ids, sites=None, baseline: int = 0) -> np.ndarray:
    """``(n,)`` ``f_i``: the site average of `f_site` (blocked over sites)."""
    ids = _ids(store, ids)
    idx = _site_index(store, sites)
    if idx.size == 0:
        raise ValueError("no sites")
    tot = np.zeros(ids.size)
    for block in _blocks(idx, 2 * ids.size):
        tot += f_site(store, ids, block, baseline).sum(axis=1)
    return tot / idx.size


#: Site-level accessors: name -> ``fn(store, ids, sites=None, baseline=0) -> (n, m)``. The
#: building blocks for the site-level variables ``T_m``, ``T_p``, ``x_perp``... of the quantity
#: API (the psgw symbols in the module notes). ``baseline`` is read by ``f_site`` only.
SITE_ACCESSORS = {
    "T_m": lambda s, i, k=None, baseline=0: transmission_indicator(s, i, k)[:, 0],
    "T_p": lambda s, i, k=None, baseline=0: transmission_indicator(s, i, k)[:, 1],
    "x_perp_m": lambda s, i, k=None, baseline=0: segregation_residual(s, i, k)[:, 0],
    "x_perp_p": lambda s, i, k=None, baseline=0: segregation_residual(s, i, k)[:, 1],
    "x_perp": lambda s, i, k=None, baseline=0: segregation_residual(s, i, k).sum(axis=1),
    "x_untr_m": lambda s, i, k=None, baseline=0: untransmitted(s, i, k)[:, 0],
    "x_untr_p": lambda s, i, k=None, baseline=0: untransmitted(s, i, k)[:, 1],
    "f_site": lambda s, i, k=None, baseline=0: f_site(s, i, k, baseline),
}


# -- algebra variables -------------------------------------------------------------------------

def _store(ctx):
    if ctx.pop is None:
        raise MissingDataError("transmission and IBD need genomes: a bare Pedigree has none")
    return ctx.pop.genome


def _need_genomes(ctx, ids, what: str) -> None:
    ctx.pop.require_genotypes(ids, what)


def mz_alias(ctx, base: int):
    """The pedigree's `mz_alias` when it matters (a baseline after the founders), else None."""
    if int(base or 0) <= 0:
        return None
    return getattr(ctx.pedigree, "mz_alias", None)


@variable("f", needs=("origin",))
def _var_f(ctx, trait, ids, options):
    """Realized inbreeding coefficient ``f_i`` (psgw ``f_i``): the fraction of sites at which the
    two alleles of the individual are IBD since the founders (or since ``base_generation``).
    Its expectation given the pedigree is ``f_hat``."""
    store = _store(ctx)
    base = int(options.get("base_generation") or 0)
    _need_genomes(ctx, ids, "the realized inbreeding coefficient")
    return ctx.cached(("f_realized", base, ids.tobytes()),
                      lambda: realized_f(store, ids, None, base))


def _theta_columns(ctx, a, b, base: int) -> np.ndarray:
    key = ("theta_uv", base, a.tobytes(), b.tobytes())
    return ctx.cached(key, lambda: theta_site_average(_store(ctx), a, b, None, base,
                                                      mz_alias(ctx, base)))


def _pair_theta(col):
    def fn(ctx, a, b, relation, options):
        _need_genomes(ctx, np.concatenate([a, b]), "kinship from genomes")
        th = _theta_columns(ctx, a, b, int(options.get("base_generation") or 0))
        return col(th)
    return fn


_PAIR_DOC = ("realized, averaged over all sites (not over centimorgans); IBD since the founders "
             "or since ``base_generation``")
for _name, _col, _what in (
        ("Theta", lambda th: th.mean(axis=1), "Coefficient of kinship ``Theta_ij`` (psgw)"),
        ("pi", lambda th: 2.0 * th.mean(axis=1), "Coefficient of relatedness ``2 Theta_ij`` (psgw)"),
        ("Theta_mm", lambda th: th[:, 0], "``Theta^{(mm)}_{ij}``, maternal allele of i with maternal of j"),
        ("Theta_mp", lambda th: th[:, 1], "``Theta^{(mp)}_{ij}``, maternal allele of i with paternal of j"),
        ("Theta_pm", lambda th: th[:, 2], "``Theta^{(pm)}_{ij}``, paternal allele of i with maternal of j"),
        ("Theta_pp", lambda th: th[:, 3], "``Theta^{(pp)}_{ij}``, paternal allele of i with paternal of j")):
    _fn = _pair_theta(_col)
    _fn.__doc__ = f"{_what}: {_PAIR_DOC}."
    variable(_name, unit="pair", needs=("origin",))(_fn)


# -- registered functions ----------------------------------------------------------------------

def _sample_sites(ctx, n_sites, seed_key) -> np.ndarray:
    M = _store(ctx).n_sites
    n = M if n_sites is None else int(n_sites)
    if n_sites is None and M > MAX_SITES:
        raise ValueError(f"the map has {M} sites; give n_sites (at most {MAX_SITES} are read "
                         "by default)")
    if n >= M:
        return np.arange(M, dtype=np.int64)
    rng = ctx.stream("quantities:transmission:sites", int(seed_key))
    return np.sort(rng.choice(M, size=n, replace=False)).astype(np.int64)


def _offspring_ids(ctx) -> np.ndarray:
    store = _store(ctx)
    ids = ctx.ids[store.generation_of(ctx.ids) > 0]
    if ids.size == 0:
        raise MissingDataError("the cohort has no individuals with parents recorded")
    _need_genomes(ctx, ids, "transmission")
    mo, fa = store.parents(ids)
    _need_genomes(ctx, np.concatenate([mo, fa]), "transmission (the parents' genotypes)")
    return ids


def _mean_se(per_unit: np.ndarray) -> Estimate:
    n = per_unit.size
    se = float(per_unit.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return Estimate(float(per_unit.mean()), se, "analytic", int(n))


@quantity("T_mean", needs=("transmission",), index="side")
def T_mean(ctx, args, *, n_sites=None, seed_key=0):
    """Mean transmission indicator ``T^{(u)}_{ik}`` over the cohort's individuals with parents
    and over sites, for ``u`` = ``m`` and ``p`` (expectation 1/2 under Mendel's first law).
    The standard error is over individuals (each contributes its mean over sites)."""
    store, ids = _store(ctx), _offspring_ids(ctx)
    idx = _sample_sites(ctx, n_sites, seed_key)
    tot = np.zeros((ids.size, 2))
    for block in _blocks(idx, 2 * ids.size):
        tot += transmission_indicator(store, ids, block).sum(axis=2)
    tot /= idx.size
    return {"m": _mean_se(tot[:, 0]), "p": _mean_se(tot[:, 1])}


@quantity("T_mismatch", needs=("transmission", "haplotypes"), dimensionless=True, parents=True)
def T_mismatch(ctx, args, *, n_sites=None, seed_key=0):
    """Fraction of ``(i, u, k)`` for which ``x^{(u)}_{ik} != T x^{(m)}_{u(i),k} + (1 - T)
    x^{(p)}_{u(i),k}``: ``0`` exactly when ``T`` reproduces the offspring haplotypes from the
    parental ones (the transmission records and the genomes agree)."""
    store, ids = _store(ctx), _offspring_ids(ctx)
    idx = _sample_sites(ctx, n_sites, seed_key)
    bad = total = 0
    for block in _blocks(idx, 6 * ids.size):
        T = transmission_indicator(store, ids, block).astype(np.int64)
        own = store.haplotypes(ids, block).astype(np.int64)
        hm, hf = _parent_haplotypes(store, ids, block)
        for u, par in enumerate((hm, hf)):
            want = T[:, u] * par[:, 0] + (1 - T[:, u]) * par[:, 1]
            bad += int((want != own[:, u]).sum())
            total += want.size
    return Estimate(bad / total, 0.0, "exact", int(ids.size))


@quantity("x_perp_var", needs=("haplotypes",), index="side", parents=True)
def x_perp_var(ctx, args, *, n_sites=None, seed_key=0):
    """Variance across the cohort's individuals of the allele segregation residual
    ``x^{perp(u)}_{ik}`` (sides ``m`` and ``p``) and of the genotype residual ``x^perp_{ik}``
    (``total``), at each site, averaged over sites (writeup ``eq:seg-var-allele``:
    ``(p_k q_k - D_{k/k})/2`` per allele side). Variance denominator ``n``."""
    store, ids = _store(ctx), _offspring_ids(ctx)
    idx = _sample_sites(ctx, n_sites, seed_key)
    acc = np.zeros(3)
    for block in _blocks(idx, 6 * ids.size):
        r = segregation_residual(store, ids, block)
        for c, x in enumerate((r[:, 0], r[:, 1], r.sum(axis=1))):
            acc[c] += x.var(axis=0).sum()
    acc /= idx.size
    n = int(ids.size)
    return {k: Estimate(float(v), None, "none", n) for k, v in zip(("m", "p", "total"), acc)}


@quantity("x_perp_corr", needs=("haplotypes",), index="side", dimensionless=True, parents=True)
def x_perp_corr(ctx, args, *, n_sites=None, seed_key=0):
    """Correlation across individuals between ``x^{perp(u)}_{ik}`` and the genotype
    ``x_{u(i),k}`` of the parent on that side (zero: the residual is uncorrelated with the
    parental genotype, writeup ``eq:allele-transmit-T``), averaged over the sites at which both
    vary. Index: side ``m`` and ``p``."""
    store, ids = _store(ctx), _offspring_ids(ctx)
    idx = _sample_sites(ctx, n_sites, seed_key)
    acc, used = np.zeros(2), np.zeros(2, dtype=np.int64)
    mo, fa = store.parents(ids)
    for block in _blocks(idx, 8 * ids.size):
        r = segregation_residual(store, ids, block)
        for u, par in enumerate((mo, fa)):
            xp = store.genotypes(par, block).astype(np.float64)
            a, b = r[:, u] - r[:, u].mean(axis=0), xp - xp.mean(axis=0)
            den = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
            ok = den > 0
            acc[u] += ((a * b).sum(axis=0)[ok] / den[ok]).sum()
            used[u] += int(ok.sum())
    n = int(ids.size)
    return {k: Estimate(float(acc[u] / used[u]) if used[u] else float("nan"), None, "none", n)
            for u, k in enumerate(("m", "p"))}


@quantity("x_untr_mean", needs=("haplotypes",), index="side", parents=True)
def x_untr_mean(ctx, args, *, n_sites=None, seed_key=0):
    """Mean untransmitted allele ``x^{untr(u)}_{ik}`` (the parent's allele not passed on), per
    side, over individuals and sites, with the mean transmitted allele alongside as
    ``x_trans_m`` and ``x_trans_p``; their difference is the transmission distortion
    (zero in expectation)."""
    store, ids = _store(ctx), _offspring_ids(ctx)
    idx = _sample_sites(ctx, n_sites, seed_key)
    un, tr = np.zeros((ids.size, 2)), np.zeros((ids.size, 2))
    for block in _blocks(idx, 6 * ids.size):
        un += untransmitted(store, ids, block).sum(axis=2)
        tr += store.haplotypes(ids, block).sum(axis=2)
    un /= idx.size
    tr /= idx.size
    return {"m": _mean_se(un[:, 0]), "p": _mean_se(un[:, 1]),
            "x_trans_m": _mean_se(tr[:, 0]), "x_trans_p": _mean_se(tr[:, 1])}


def ibd_member_rows(store, ids, sites=None, baseline: int = 0, alias=None) -> np.ndarray:
    """``(n,)`` ``r_i``: the mean over sites and over the ``4 (n - 1)`` (allele of ``i``, allele of
    another member) pairs of ``Theta^{(uv)}_{ijk}`` (IBD since ``baseline``), for every member of
    ``ids`` against all the others. Its mean is the all-pairs IBD probability ``P``.

    At each site the ``2n`` alleles are sorted by baseline-allele label; an allele is IBD with
    every other allele of its label, less the member's own other allele when that one carries the
    label too (``f_ik``). ``alias``: identical twins (`allele_origin`)."""
    ids = _ids(store, ids)
    n = ids.size
    idx = _site_index(store, sites)
    if n < 2:
        raise ValueError("needs at least two individuals")
    if idx.size == 0:
        raise ValueError("no sites")
    tot = np.zeros(n)
    rows = np.arange(2 * n)[:, None]
    for block in _blocks(idx, 12 * n):
        o = allele_origin(store, ids, block, baseline, alias)          # (n, 2, m)
        lab = o.reshape(2 * n, -1)
        order = np.argsort(lab, axis=0, kind="stable")
        srt = np.take_along_axis(lab, order, axis=0)
        new = np.ones(srt.shape, dtype=bool)
        new[1:] = srt[1:] != srt[:-1]
        start = np.maximum.accumulate(np.where(new, rows, 0), axis=0)
        last = np.where(np.r_[new[1:], np.ones((1, srt.shape[1]), dtype=bool)], rows, 2 * n)
        stop = np.minimum.accumulate(last[::-1], axis=0)[::-1]
        count = np.empty_like(start)
        np.put_along_axis(count, order, stop - start + 1, axis=0)     # alleles with my label
        count = count.reshape(n, 2, -1)
        own = (o[:, 0] == o[:, 1]).astype(np.int64)                    # f_ik
        tot += (count[:, 0] + count[:, 1] - 2 - 2 * own).sum(axis=1)
    return tot / (4.0 * (n - 1) * idx.size)


@quantity("N_e", needs=("origin",))
def effective_size(ctx, args, *, n_pairs=None, n_sites=1000, baseline=None, seed_key=0):
    """Effective population size ``N_e = 1 / (2 P)`` (writeup section 1.3), with ``P`` the
    realized probability that an allele of one and an allele of another, distinct member of
    the cohort's generation are IBD since the baseline generation (default: the generation
    before the cohort's). ``P`` is the mean of ``Theta^{(uv)}_{ijk}`` over all ordered pairs of
    distinct members (or ``n_pairs`` random ones), the four ``(u, v)`` and ``n_sites`` random
    sites. The cohort must lie in one generation. Standard error: delta method on that of ``P``,
    over members (``N_e`` is infinite when no pair shares an allele). See the module notes for
    the baseline and generation the writeup's ``N_e`` needs."""
    store = _store(ctx)
    gens = np.unique(store.generation_of(ctx.ids))
    if gens.size != 1:
        raise ValueError("N_e is a property of one generation: restrict the cohort or use "
                         "on: {generation: each}")
    g = int(gens[0])
    base = g - 1 if baseline is None else int(baseline)
    if base < 0:
        raise ValueError("the founders have no earlier generation: give baseline= or evaluate a "
                         "later generation")
    ids = ctx.ids
    if ids.size < 2:
        raise ValueError("N_e needs at least two individuals")
    _need_genomes(ctx, ids, "N_e")
    idx = _sample_sites(ctx, n_sites, seed_key)
    if n_pairs is None:
        r = ibd_member_rows(store, ids, idx, base, mz_alias(ctx, base))
        P = float(r.mean())
        se_P = float(2.0 * r.std(ddof=1) / np.sqrt(r.size))
        n_units = int(ids.size)
    else:
        rng = ctx.stream("quantities:N_e", int(seed_key))
        a = rng.integers(0, ids.size, size=int(n_pairs))
        b = rng.integers(0, ids.size - 1, size=int(n_pairs))
        b = np.where(b >= a, b + 1, b)                               # distinct individuals
        th = theta_site_average(store, ids[a], ids[b], idx, base,
                                mz_alias(ctx, base)).mean(axis=1)
        P = float(th.mean())
        se_P = float(th.std(ddof=1) / np.sqrt(th.size)) if th.size > 1 else float("nan")
        n_units = int(th.size)
    if P <= 0:
        return Estimate(float("inf"), float("nan"), "analytic", n_units)
    return Estimate(1.0 / (2.0 * P), se_P / (2.0 * P * P), "analytic", n_units)
