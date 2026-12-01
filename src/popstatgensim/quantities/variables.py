"""Variables: named values per unit (integration design, section 3.2).

A variable is registered once with :func:`variable` and is then usable in every request. Its
*unit* says where it can appear:

- ``individual`` variables are read at a role: bare (``y``) in an individual statistic, or
  ``y[mother]``, ``y[father]`` for the parents; ``y[i]``, ``y[j]`` for the two members in a
  pair statistic.
- ``pair`` variables are properties of the pair itself and appear bare in a pair statistic
  (``mean(Theta_hat; pairs=full_siblings)``).

Each variable declares what it **needs** (``values``, ``pedigree``, ``unions``; later
``genotypes``, ``haplotypes``, ``origin``, ``transmission``), which the engine uses to plan and
to refuse requests a source cannot serve, and whether it is **exact**: a pedigree expectation
with no sampling noise (the hat variables), so that a statistic of exact variables over an
enumerated index set has ``se = 0`` (``se_method: exact``).

Names not registered here are looked up, in order, as a trait name (its observed value), a
component of the request's trait (``additive``, ``noise``, ``transmission``, ...), and an attribute column of the
individual table (``x``, ``ancestry_<deme>``, ...). A variable can be qualified by its trait,
``edu.g[i]``; otherwise the request's ``trait=`` option, or the population's only trait, is
used.

Site-level variables (``genotype`` and ``site`` units) are registered by `quantities.site`; a
name registered there shadows a same-named attribute column (``x``, ``p``, ``q``), while a trait
component may not be named like a registered variable (`complete` refuses it), so the lookup
never has to choose between the two.

Value variables (psgw section 1.1)
----------------------------------
``y``         the observed value (after any link)
``g``         the genetic value of the individual's own genotype, whatever its form: additive,
              dominance, gene-by-gene interaction (D-0038; `traits.Truth`)
``g_add``     the additive part of ``g``
``e``         ``latent - g``: everything else, before any link, so ``latent = g + e`` exactly
``liability`` the latent value (the sum of the components; ``y`` for a trait without a link)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.errors import MissingDataError

__all__ = ["Variable", "VARIABLES", "variable", "variable_names", "UNITS", "SITE_UNITS"]


@dataclass(frozen=True)
class Variable:
    """A registered variable (see the module notes)."""

    name: str
    unit: str
    fn: Callable
    needs: tuple[str, ...] = ()
    exact: bool = False
    per_trait: bool = False
    doc: str = ""
    #: origin letters the variable's name carries and reads from the request's origin binding
    #: (``Theta_uv``: ``("u", "v")``); see `quantities.origins`.
    origin: tuple[str, ...] = ()
    #: the variable is undefined for an individual without both parents recorded: a statistic
    #: that reads it uses only the individuals that have them (like ``v[mother]``).
    parents: bool = False


#: Units of variables. ``genotype`` (individual and site) and ``site`` variables are served by
#: `quantities.site`: ``fn(ctx, trait, ids, sites, options) -> (len(ids), len(sites))`` and
#: ``fn(ctx, trait, sites, options) -> (len(sites),)``. ``pair_site`` (pair and site) variables
#: are ``fn(ctx, a, b, sites, options) -> (len(a), len(sites))``.
UNITS = ("individual", "pair", "genotype", "site", "pair_site")
SITE_UNITS = ("genotype", "site", "pair_site")

#: Every registered variable, by name.
VARIABLES: dict[str, Variable] = {}


def variable(name: str, *, unit: str = "individual", needs: tuple[str, ...] = (),
             exact: bool = False, per_trait: bool = False, origin: tuple[str, ...] = (),
             parents: bool = False):
    """Register a variable.

    An ``individual`` variable is ``fn(ctx, trait, ids, options) -> (len(ids),) float64``; a
    ``pair`` variable is ``fn(ctx, a, b, relation, options) -> (len(a),) float64`` with
    ``relation`` the relation name the pairs come from (None for a path signature).
    ``per_trait`` variables receive the resolved trait name; others receive None. ``origin``
    and ``parents`` are described on `Variable`.
    """
    if unit not in UNITS:
        raise ValueError(f"unit is one of {UNITS}")

    def deco(fn: Callable) -> Callable:
        if name in VARIABLES:
            raise ValueError(f"variable {name!r} is already registered")
        VARIABLES[name] = Variable(name, unit, fn, tuple(needs), exact, per_trait,
                                   (fn.__doc__ or "").strip(), tuple(origin), parents)
        return fn

    return deco


def variable_names(unit: str | None = None) -> list[str]:
    """Registered variable names (of one unit, if given)."""
    return [n for n, v in VARIABLES.items() if unit is None or v.unit == unit]


# -- trait values ------------------------------------------------------------------------------

def _latent(ctx, trait: str) -> np.ndarray:
    from ..traits.components.base import LIABILITY

    def build():
        has_link = ctx.architecture[trait].link is not None
        return ctx.values.get(trait, LIABILITY if has_link else None)

    return ctx.population_column(("latent", trait), build)


def _weighted(ctx, trait: str, key: str, parts) -> np.ndarray:
    from ..traits.components.base import parse_ref

    def build():
        out = np.zeros(ctx.n_population)
        for ref, w in parts(ctx.architecture, trait).items():
            t, c = parse_ref(ref)
            out += w * ctx.values.get(t, c)
        return out

    return ctx.population_column((key, trait), build)


def _g(ctx, trait: str) -> np.ndarray:
    from ..traits.truth import g_parts

    return _weighted(ctx, trait, "g", g_parts)


def _g_add(ctx, trait: str) -> np.ndarray:
    from ..traits.truth import additive_parts

    return _weighted(ctx, trait, "g_add", additive_parts)


@variable("y", needs=("values",), per_trait=True)
def _var_y(ctx, trait, ids, options):
    """The observed value of the trait (after any link)."""
    return ctx.population_column(("y", trait), lambda: ctx.values.get(trait, None))[ids]


@variable("g", needs=("values",), per_trait=True)
def _var_g(ctx, trait, ids, options):
    """Genetic value of the own genotype: additive, dominance and gene-by-gene interaction
    (``Truth``'s ``g``, D-0038)."""
    return _g(ctx, trait)[ids]


@variable("g_add", needs=("values",), per_trait=True)
def _var_g_add(ctx, trait, ids, options):
    """The additive part of ``g`` (``Truth``'s ``g_add``): its ``Additive`` components."""
    return _g_add(ctx, trait)[ids]


@variable("e", needs=("values",), per_trait=True)
def _var_e(ctx, trait, ids, options):
    """``latent - g`` (before any link), so that ``latent = g + e`` by construction."""
    return ctx.population_column(("e", trait), lambda: _latent(ctx, trait) - _g(ctx, trait))[ids]


@variable("liability", needs=("values",), per_trait=True)
def _var_liability(ctx, trait, ids, options):
    """The latent value: the sum of the trait's components (``y`` when it has no link)."""
    return _latent(ctx, trait)[ids]


# -- demographic columns -----------------------------------------------------------------------

def _column(name):
    def fn(ctx, trait, ids, options):
        return ctx.individual_column(name)[ids].astype(np.float64)
    fn.__doc__ = f"The individual's ``{name}`` column."
    return fn


for _name in ("sex", "deme", "generation"):
    variable(_name, needs=("individuals",))(_column(_name))


@variable("n_offspring", needs=("pedigree",))
def _var_n_offspring(ctx, trait, ids, options):
    """Number of recorded offspring (as mother or father)."""
    ped = ctx.pedigree

    def build():
        m, f = ped.mother, ped.father
        return (np.bincount(m[m >= 0], minlength=ped.n)
                + np.bincount(f[f >= 0], minlength=ped.n)).astype(np.float64)

    return ctx.population_column(("n_offspring",), build)[ids]


@variable("n_mates", needs=("pedigree",))
def _var_n_mates(ctx, trait, ids, options):
    """Number of distinct mates (childless matings included where recorded)."""
    ped = ctx.pedigree

    def build():
        e = ped.mate_edges
        return np.bincount(e.ravel(), minlength=ped.n).astype(np.float64)

    return ctx.population_column(("n_mates",), build)[ids]


@variable("f_hat", needs=("pedigree",), exact=True)
def _var_f_hat(ctx, trait, ids, options):
    """Pedigree inbreeding coefficient (psgw ``\\widehat f_i``), relative to the founders or to
    ``base_generation``."""
    return ctx.pedigree.inbreeding(ids, options.get("base_generation"))


# -- pair variables ----------------------------------------------------------------------------

@variable("Theta_hat", unit="pair", needs=("pedigree",), exact=True)
def _var_theta_hat(ctx, a, b, relation, options):
    """Pedigree coefficient of kinship (psgw ``\\widehat\\Theta_{ij}``), relative to the
    founders or to ``base_generation``."""
    return ctx.kinship(a, b, options.get("base_generation"))


@variable("pi_hat", unit="pair", needs=("pedigree",), exact=True)
def _var_pi_hat(ctx, a, b, relation, options):
    """Pedigree coefficient of relatedness, ``2 Theta_hat`` (psgw ``\\widehat\\pi_{ij}``)."""
    return 2.0 * ctx.kinship(a, b, options.get("base_generation"))


@variable("round", unit="pair", needs=("pedigree",))
def _var_round(ctx, a, b, relation, options):
    """Matching round of the mating joining the pair (``pairs=mates`` only)."""
    ped = ctx.pedigree
    if relation != "mates":
        raise ValueError(f"'round' is a variable of mate pairs, not of {relation!r}")
    key = np.minimum(a, b) * ped.n + np.maximum(a, b)
    keys = ped.mate_edges[:, 0] * ped.n + ped.mate_edges[:, 1]
    pos = np.searchsorted(keys, key)
    return ped.mate_round[pos].astype(np.float64)


# -- fallback lookup ---------------------------------------------------------------------------

def is_data_name(ctx, name: str, trait: str | None) -> bool:
    """Whether ``name`` is a trait, a component of the request's trait or an attribute column."""
    return bool((ctx.has_values and name in ctx.architecture.trait_names)
                or (ctx.has_values and ctx.trait_has_component(ctx.trait(trait, required=False), name))
                or name in ctx.attribute_names())


def role_constant(ctx, name: str, ids: np.ndarray) -> np.ndarray | None:
    """``role.<id>``: the role number of the design's person ``<id>``, at every individual (so
    ``role == E`` selects that person in every copy of a designed pedigree); None when ``role``
    is a trait or the population has no designed pedigree."""
    if ctx.has_values and "role" in ctx.architecture.trait_names:
        return None
    k = ctx.role_ids().index(name) if name in ctx.role_ids() else None
    if k is None:
        raise ValueError(f"role.{name}: {name!r} is not a person of the designed pedigree "
                         f"(persons: {', '.join(ctx.role_ids()) or 'none, the population has no designed pedigree'})")
    return np.full(len(ids), float(k))


def resolve_individual(ctx, name: str, trait: str | None, ids: np.ndarray, options) -> np.ndarray:
    """Values of individual variable ``name`` at global indices ``ids`` (see module notes)."""
    if trait == "role":
        out = role_constant(ctx, name, ids)
        if out is not None:
            return out
    v = VARIABLES.get(name)
    if v is not None and v.unit == "pair" and is_data_name(ctx, name, trait):
        v = None                                      # a data column named like a pair variable
    if v is not None:
        if v.unit in SITE_UNITS:
            raise ValueError(f"{name!r} is a {v.unit}-level variable: ask for one value per site "
                             "with by=site, or use over=sites")
        if v.unit != "individual":
            raise ValueError(f"{name!r} is a pair variable: use it bare in a pair statistic")
        t = ctx.trait(trait) if v.per_trait else None
        out = np.asarray(v.fn(ctx, t, ids, options), dtype=np.float64)
    elif ctx.has_values and name in ctx.architecture.trait_names:
        if trait is not None:
            raise ValueError(f"{trait}.{name}: a trait name cannot be qualified")
        out = _var_y(ctx, name, ids, options)
    elif ctx.has_values and ctx.trait_has_component(ctx.trait(trait, required=False), name):
        t = ctx.trait(trait)
        out = ctx.population_column(("component", t, name), lambda: ctx.values.get(t, name))[ids]
    elif name in ctx.attribute_names():
        out = np.asarray(ctx.individual_column(name), dtype=np.float64)[ids]
    else:
        raise ValueError(
            f"unknown variable {name!r}: not a registered variable "
            f"({', '.join(variable_names('individual'))}), a trait, a component of "
            f"{ctx.trait(trait, required=False)!r} or an attribute ({', '.join(ctx.attribute_names())})")
    if np.isnan(out).any():
        raise MissingDataError(f"{name!r} is undefined for {int(np.isnan(out).sum())} of the "
                               "units (were their generations evaluated?)")
    return out


def lookup(name: str) -> Variable | None:
    """The registered variable called ``name``, or None for components and attributes."""
    return VARIABLES.get(name)
