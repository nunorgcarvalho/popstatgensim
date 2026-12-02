"""Pedigree variables: distances, most recent common ancestors and coalescence paths.

Pair variables of the writeup's pedigree vocabulary (psgw v2 sections 1.3 and 1.6; integration
design, section 3.2; inventory gaps G3, G6, G8). All are exact: they are properties of the
pedigree, with no sampling, so a statistic of them over an enumerated relation has ``se = 0``.
They work on a population and on a bare `Pedigree` (exact pedigree mode), and every one that
traces ancestry takes ``base_generation`` (individuals at or before it are founders, the
writeup's ``t_B``): an integer generation, or ``latest-k``, ``k`` generations above the latest
generation of the population (``base_generation=latest-3``: the great-grandparents of the
youngest generation are the founders, whatever the number of generations simulated).

==================  ===========================================================================
variable            meaning (psgw symbol)
==================  ===========================================================================
``d_mu``            mating distance ``\\dmu_{ij}``: matings on the mating chain joining the two;
                    0 for ``i = j``, ``inf`` across trees of the mating graph
``d_lin``           lineal distance ``\\dlin_{ij}``: ``|t_i - t_j|`` for lineal relatives, else
                    ``inf``
``d_deg``           genetic degree ``\\ddeg_{ij}`` (``eq:genetic-degree``): the coalescence-path
                    length, minus one for full relatives; ``inf`` when unrelated
``d_deg_kinship``   ``-log2(pi_hat)`` (``eq:degree-kinship``; not an integer outside a
                    well-behaved pedigree); ``inf`` when unrelated
``n_mrca``          number of most recent common ancestors ``|\\widehat{\\mathcal{A}}_{ij}|``
``t_hat``           generation of the MRCAs, ``\\hat t_{ij}``; ``-inf`` when unrelated
``cpath_length``    ``(t_i - t_hat) + (t_j - t_hat)`` (``eq:cpath-length``); ``inf`` when unrelated
``max_mrcas_violated``  1 when the pair violates any clause of ``Max-MRCAs``, else 0
``unrelated_mates_violated``  1 when a mated couple in the pair's recent ancestry (from their
                    MRCAs down to the pair) is related, else 0 (``Unrelated-mates`` for the pair)
``n_cpaths``        number of possible coalescence paths ``|\\Cset(i,j)|``
``Theta_hat_cpaths``  ``(1/4) sum 2^-|C|`` over ``\\Cset(i,j)`` (``eq:kinship-cpaths``); equals
                    ``Theta_hat``, computed the other way
``Theta_hat_mm`` ...  expected IBD state of one allele pair, ``\\widehat\\Theta^{(uv)}_{ij}``, for
``Theta_hat_pp``    ``uv`` in ``mm, mp, pm, pp`` (``eq:ibd-cpaths``)
==================  ===========================================================================

Registered function: ``max_mrcas_violations(; pairs=<relation>, base_generation=)`` counts the
pairs of one relation (default ``all_pairs`` of the cohort) violating each clause of
``Max-MRCAs``.

None of them lists paths or ancestor pairs: they work on each member's ancestry (at most
``2^(G+1)`` ancestors, and linear in ``G`` once it spans whole generations; see `Pedigree`), in
chunks of bounded memory, so they run on full-size simulated pedigrees back to the founders.
``n_mrca``, ``t_hat`` and ``unrelated_mates_violated`` trace each pair only down to its MRCAs;
``max_mrcas_violated`` needs every common ancestor, so it traces both whole ancestries.
"""

from __future__ import annotations

import numpy as np

from ..checks.core.records import Estimate
from .registry import quantity
from .variables import variable

__all__: list[str] = []

_SIDE_PAIRS = (("m", "m"), ("m", "p"), ("p", "m"), ("p", "p"))


def _per_pair(ctx, name, a, b, options, fn):
    """Cached vectorized evaluation of ``fn(ped, a, b, base) -> (k,) values``."""
    base = options.get("base_generation")
    ped = ctx.pedigree
    return ctx.cached((name, base, a.tobytes(), b.tobytes()),
                      lambda: np.asarray(fn(ped, a, b, base), dtype=np.float64))


def _mrca_fields(ctx, a, b, options):
    """(n_mrca, t_hat) per pair, as a cached (k, 2) array; ``t_hat = -inf`` when unrelated."""
    base = options.get("base_generation")
    ped = ctx.pedigree

    def build():
        n_mrca, t_hat = ped.mrca_pairs(a, b, base)
        return np.column_stack([n_mrca.astype(np.float64), t_hat])

    return ctx.cached(("mrca", base, a.tobytes(), b.tobytes()), build)


def _tally(ctx, a, b, options):
    """(count, weight) per side pair per pair: array (k, 4, 2), sides in ``_SIDE_PAIRS`` order."""
    base = options.get("base_generation")
    ped = ctx.pedigree
    return ctx.cached(("cpaths", base, a.tobytes(), b.tobytes()),
                      lambda: ped.coalescence_tally_pairs(a, b, base_generation=base))


@variable("d_mu", unit="pair", needs=("pedigree",), exact=True)
def _var_d_mu(ctx, a, b, relation, options):
    """Mating distance (psgw ``\\dmu_{ij}``, ``eq:mating-dist``): matings on the mating chain
    joining the pair; 0 for the same individual, ``inf`` across trees of the mating graph."""
    return ctx.pedigree.mating_distance(a, b)


@variable("d_lin", unit="pair", needs=("pedigree",), exact=True)
def _var_d_lin(ctx, a, b, relation, options):
    """Lineal distance (psgw ``\\dlin_{ij}``, ``eq:lineal-dist``): ``|t_i - t_j|`` when one is an
    ancestor of the other, 0 for the same individual, else ``inf``."""
    return ctx.pedigree.lineal_distance(a, b)


@variable("d_deg", unit="pair", needs=("pedigree",), exact=True)
def _var_d_deg(ctx, a, b, relation, options):
    """Genetic degree (psgw ``\\ddeg_{ij}``, ``eq:genetic-degree``, the primary definition): the
    length of the pair's possible coalescence paths, ``|\\Cpath(i,j)|`` (``cpath_length``), minus
    one for full relatives (two MRCAs); ``inf`` for an unrelated pair. It is computed from the
    pedigree's MRCAs, not from the kinship, so ``eq:kinship-degree`` and ``eq:degree-kinship``
    are claims about it (see ``d_deg_kinship`` for the kinship form)."""
    n_mrca = _mrca_fields(ctx, a, b, options)[:, 0]
    length = _var_cpath_length(ctx, a, b, relation, options)
    out = np.where(n_mrca == 2, length - 1.0, length)
    return np.where(n_mrca == 0, np.inf, out)


@variable("d_deg_kinship", unit="pair", needs=("pedigree",), exact=True)
def _var_d_deg_kinship(ctx, a, b, relation, options):
    """Genetic degree defined from the pedigree kinship (``eq:degree-kinship``):
    ``-log2(pi_hat)``; ``inf`` for a pair with zero pedigree kinship. It equals ``d_deg`` in a
    well-behaved pedigree and is not an integer outside one."""
    pi = 2.0 * ctx.kinship(a, b, options.get("base_generation"))
    with np.errstate(divide="ignore"):
        return -np.log2(pi)


@variable("n_mrca", unit="pair", needs=("pedigree",), exact=True)
def _var_n_mrca(ctx, a, b, relation, options):
    """Number of most recent common ancestors (psgw ``|\\widehat{\\mathcal{A}}_{ij}|``): 0
    unrelated, 1 half or lineal relatives, 2 full relatives under ``Max-MRCAs``."""
    return _mrca_fields(ctx, a, b, options)[:, 0]


@variable("t_hat", unit="pair", needs=("pedigree",), exact=True)
def _var_t_hat(ctx, a, b, relation, options):
    """Generation of the most recent common ancestors (psgw ``\\hat t_{ij}``); ``-inf`` for an
    unrelated pair."""
    return _mrca_fields(ctx, a, b, options)[:, 1]


@variable("cpath_length", unit="pair", needs=("pedigree",), exact=True)
def _var_cpath_length(ctx, a, b, relation, options):
    """``|\\Cpath(i,j)| = (t_i - \\hat t_{ij}) + (t_j - \\hat t_{ij})`` (``eq:cpath-length``), the
    length shared by every possible coalescence path in a well-behaved pedigree; ``inf`` for an
    unrelated pair."""
    t_hat = _mrca_fields(ctx, a, b, options)[:, 1]
    gen = ctx.pedigree.generation.astype(np.float64)
    return (gen[a] - t_hat) + (gen[b] - t_hat)


@variable("max_mrcas_violated", unit="pair", needs=("pedigree",), exact=True)
def _var_max_mrcas_violated(ctx, a, b, relation, options):
    """1 when the pair violates any clause of the ``Max-MRCAs`` assumption (more than two
    MRCAs; two MRCAs without a child of both above each member; a common ancestor that is not
    an ancestor of an MRCA), else 0."""
    return _per_pair(ctx, "max_mrcas_violated", a, b, options,
                     lambda ped, x, y, base: ped.max_mrcas_pairs(x, y, base)["violated"])


@variable("unrelated_mates_violated", unit="pair", needs=("pedigree",), exact=True)
def _var_unrelated_mates_violated(ctx, a, b, relation, options):
    """1 when the pair's recent ancestry contains a mated couple who share a recent common
    ancestor (the ``Unrelated-mates`` assumption as it bears on the pair), else 0. The ancestry
    is every ancestor of either member at or after the generation of their MRCAs, whose parents
    are included (an inbred MRCA gives paths sourced above it); 0 for an unrelated pair. With
    ``max_mrcas_violated`` it selects the pair's well-behaved pedigree. Takes
    ``base_generation``."""
    return _per_pair(ctx, "unrelated_mates_violated", a, b, options,
                     lambda ped, x, y, base: ped.unrelated_mates_pairs(x, y, base)["violated"])


@variable("n_cpaths", unit="pair", needs=("pedigree",), exact=True)
def _var_n_cpaths(ctx, a, b, relation, options):
    """Number of possible coalescence paths, ``|\\Cset(i,j)|`` (``eq:possible-cpaths-ind``, a
    disjoint union over the four allele pairs)."""
    return _tally(ctx, a, b, options)[:, :, 0].sum(axis=1)


@variable("Theta_hat_cpaths", unit="pair", needs=("pedigree",), exact=True)
def _var_theta_hat_cpaths(ctx, a, b, relation, options):
    """Pedigree kinship as the coalescence-path sum ``(1/4) sum 2^-|C|`` over ``\\Cset(i,j)``
    (``eq:kinship-cpaths``); equal to ``Theta_hat``, which uses the kinship recursion."""
    return _tally(ctx, a, b, options)[:, :, 1].sum(axis=1) / 4.0


def _side_variable(k: int, uv: str):
    def fn(ctx, a, b, relation, options):
        return _tally(ctx, a, b, options)[:, k, 1]
    fn.__doc__ = (f"Expected IBD state of ``i``'s ``{uv[0]}`` allele and ``j``'s ``{uv[1]}`` "
                  f"allele given the pedigree, ``\\widehat\\Theta^{{({uv})}}_{{ij}}`` "
                  "(``eq:ibd-cpaths``): the sum of ``2^-|C|`` over their possible coalescence "
                  "paths.")
    return fn


for _k, (_u, _v) in enumerate(_SIDE_PAIRS):
    variable(f"Theta_hat_{_u}{_v}", unit="pair", needs=("pedigree",), exact=True)(
        _side_variable(_k, _u + _v))


@quantity("max_mrcas_violations", needs=("pedigree",), index="component")
def max_mrcas_violations(ctx, args, *, pairs="all_pairs", base_generation=None, **options):
    """Pairs of one relation (default every pair of the cohort, ``all_pairs``) that violate the
    ``Max-MRCAs`` assumption, by clause: ``n_pairs``, ``n_violated``, ``fraction`` (of pairs
    violating any clause), ``more_than_two``, ``no_shared_child``, ``stray_ancestor``
    (counts). Other options (``members``, ...) are those of the relation's index set."""
    from .units import pair_units

    opts = {**options, "base_generation": base_generation}
    units, _ = pair_units(ctx, pairs, opts)
    if len(units) != 1:
        raise ValueError("max_mrcas_violations takes one relation (not a relation set)")
    u = units[0]
    check = ctx.pedigree.max_mrcas_pairs(u.a, u.b, base_generation)
    counts = {k: int(np.count_nonzero(check[k]))
              for k in ("more_than_two", "no_shared_child", "stray_ancestor", "violated")}
    n = int(u.a.size)
    method = "none" if u.sampled else "exact"
    se = None if u.sampled else 0.0
    vals = {"n_pairs": n, "n_violated": counts["violated"],
            "fraction": counts["violated"] / n if n else float("nan"),
            "more_than_two": counts["more_than_two"],
            "no_shared_child": counts["no_shared_child"],
            "stray_ancestor": counts["stray_ancestor"]}
    return {k: Estimate(float(v), se, method, n) for k, v in vals.items()}
