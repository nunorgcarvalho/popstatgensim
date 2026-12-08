"""Realization and evaluation of trait architectures (design section 7.2).

A trait is a set of structural equations with fixed parameters. :func:`realize` samples the
parameters that are random but fixed for the life of the population (per-allele effects, field
features) against the founders' reference frequencies ``p0``. :meth:`RealizedArchitecture.evaluate`
then fills one generation's values, trait by trait and component by component in declaration
order. A few parameters are measured in the first generation evaluated and frozen (liability
thresholds, gene-environment loadings, standardizations); they are kept in
:attr:`RealizedArchitecture.frozen`. Variances and covariances are outcomes: only ``pin=True``
forces one, and it is recorded.

Genetic values
--------------
All genetic components of all traits are computed from one pass over the union of their causal
sites, in blocks: each block is decoded once for the generation's individuals and, for parental
components, once for their parents (rows looked up by index, so mother and father come from the
same decode). ``sum_j T_ij b_j`` accumulates in float64 for every component at once
(:func:`popstatgensim.traits._kernels.gather_dot`); each component's ``evaluate`` then subtracts
its centering term (see :mod:`popstatgensim.traits.components.genetic`).

Random streams
--------------
Every draw comes from a stream named after the trait and component it belongs to, so changing one
trait's specification does not change another trait's effects or noise:

==================================== ======================= =========================================
stream                               key                     draws
==================================== ======================= =========================================
``effects:<t.c>[+<t.c>...]``         (none)                  causal sites and effects of a correlated set
``field:<t.c>``                      (none)                  random Fourier features of a Field
``noise:<t.c>``                      generation              Noise
``group:<t.c>``                      generation              family Group draws, one per family
``group_label:<t.c>``                label // 1024           persistent Group draw of each label
==================================== ======================= =========================================

Diagnostics
-----------
``evaluate`` returns None (the contract) and stores a dict per generation in
:attr:`RealizedArchitecture.diagnostics` ``[g]``, with plain JSON values:

- ``generation``, ``n``;
- ``no_parents``: ``{"t.c": k}``, individuals that got 0 from a component needing parents
  (``ParentalGenetic``, ``Transmission``, family ``Group``) because they have none (founders);
- ``missing_parent_values``: ``{"t.c": k}``, individuals with parents whose source value was
  undefined (left out of the parents' mean, as in the alpha);
- ``unlabeled``: ``{"t.c": k}``, individuals without a group label (value 0);
- ``new_labels``: ``{"t.c": k}``, persistent group labels first seen in this generation;
- ``pinned``: ``{"t.c": factor}``, the rescaling applied by ``pin=True`` (None if the component
  had no variance to rescale);
- ``frozen``: ``{"t.c.key": value}``, parameters measured and frozen in this generation;
- ``deferred``: ``{"t.c": reason}``, frozen parameters that could not be measured yet.
"""

from __future__ import annotations

import math
import operator
from functools import partial

import numpy as np

from ..core.errors import MissingDataError
from ..genome.founders import FounderHaplotypes
from .architecture import Architecture, check_architecture
from .components.base import LIABILITY, parse_ref
from .components.environmental import FAMILY_GROUPS, Field
from .components.genetic import GeneticComponent
from .effects import explicit_effects, sample_set

__all__ = ["TraitContext", "Evaluation", "RealizedArchitecture", "realize"]

_OWN_TERMS = ("dosage", "het")
_LABEL_BLOCK = 1024
_MIN_BLOCK, _MAX_BLOCK = 64, 8192


def _kernels():
    from . import _kernels

    return _kernels


def _read_only(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


# ---------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------


class TraitContext:
    """Everything the engine reads to evaluate one generation.

    Built by the ``Population`` orchestrator for each generation, or by hand::

        ctx = TraitContext(store, individuals, values, streams, p0, generation=1)

    Parameters
    ----------
    store : GenomeStore
        Holds this generation and (for parental components) its parents.
    table : Individuals
        The individual table; must agree with ``store`` on the generation's rows and parents.
    values : TraitValues
    streams : Streams
    p0 : (M,) float64
        Reference frequencies (the founders' ``freq``).
    generation : int
        Negative counts from the latest.
    block_bytes : int
        Bound on the bytes of one decoded genotype block.
    coords : (D, d) float64, optional
        Coordinates of the demes this generation was born in, for ``Field(on="deme")``. The
        population passes the coordinates of the structure in force when the generation was
        made (the structure may change between runs); None falls back to the coordinates the
        architecture was realized with.

    Attributes
    ----------
    generation : int
    rows : slice
        Global index range of the generation.
    individuals : (n,) int64
        Global indices of the generation.
    has_parents : (n,) bool
    mother, father : (n,) int64
        Global indices of the parents, -1 for founders.
    parents : (P,) int64
        Sorted unique parents of the generation (decoded once per block of sites).
    """

    def __init__(self, store, table, values, streams, p0, generation: int, *,
                 block_bytes: int = 2**26, coords=None) -> None:
        n_gen = table.n_generations
        g = operator.index(generation)
        if not -n_gen <= g < n_gen:
            raise IndexError(f"generation {generation} does not exist; there are {n_gen}")
        g %= n_gen
        rows = table.generation_slice(g)
        if store.n_generations <= g or store.generation_slices[g] != rows:
            have = store.generation_slices[g] if store.n_generations > g else "missing"
            raise ValueError(f"the genome store and the individual table disagree on generation "
                             f"{g} (store: {have}, table: {rows})")
        self.store, self.table, self.values, self.streams = store, table, values, streams
        self.generation = g
        self.rows = rows
        self.individuals = _read_only(np.arange(rows.start, rows.stop, dtype=np.int64))
        self.n = rows.stop - rows.start
        par = table.parents_of(self.individuals)
        self.mother = _read_only(np.ascontiguousarray(par[:, 0]))
        self.father = _read_only(np.ascontiguousarray(par[:, 1]))
        sm, sf = store.parents(self.individuals)
        if not (np.array_equal(sm, self.mother) and np.array_equal(sf, self.father)):
            raise ValueError(f"the genome store and the individual table disagree on the parents "
                             f"of generation {g}")
        self.has_parents = _read_only((self.mother >= 0) & (self.father >= 0))
        p0 = np.asarray(p0, dtype=np.float64)
        if p0.shape != (store.n_sites,):
            raise ValueError(f"p0 must have shape ({store.n_sites},), got {p0.shape}")
        self.p0 = p0
        self.block_bytes = int(block_bytes)
        has = self.has_parents
        self.parents = _read_only(np.unique(np.concatenate([self.mother[has], self.father[has]])))
        self._mrow = np.full(self.n, -1, dtype=np.int64)
        self._frow = np.full(self.n, -1, dtype=np.int64)
        self._mrow[has] = np.searchsorted(self.parents, self.mother[has])
        self._frow[has] = np.searchsorted(self.parents, self.father[has])
        self._cache: dict[str, tuple] = {}
        self._readers: dict[str, object] = {}
        if coords is not None:
            coords = np.array(coords, dtype=np.float64)
            if coords.ndim != 2:
                raise ValueError("coords must be a (D, d) array")
            coords.setflags(write=False)
        self.coords = coords

    def _decode(self, who: str, sites) -> np.ndarray:
        """Genotypes of the individuals or of the unique parents at ``sites``; last one cached."""
        if sites is not None and not isinstance(sites, slice):
            sites = np.asarray(sites, dtype=np.int64)
        hit = self._cache.get(who)
        if hit is not None:
            old, x = hit
            if (isinstance(sites, np.ndarray) and isinstance(old, np.ndarray)
                    and np.array_equal(old, sites)) or (not isinstance(sites, np.ndarray) and old == sites):
                return x
        rd = self._readers.get(who)
        if rd is None:  # resolve the individuals once, decode block after block
            rd = self._readers[who] = self.store.reader(
                self.individuals if who == "self" else self.parents)
        x = rd.genotypes(sites)
        x.setflags(write=False)
        self._cache[who] = (sites.copy() if isinstance(sites, np.ndarray) else sites, x)
        return x

    def genotypes(self, sites) -> np.ndarray:
        """(n, m) uint8 dosages of the generation at ``sites``, decoded once and cached."""
        return self._decode("self", sites)

    def parent_genotypes(self, sites) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(x, mother_row, father_row)``: (P, m) dosages of :attr:`parents` and each individual's
        row in it (-1 without parents). One decode serves both parents."""
        return self._decode("parents", sites), self._mrow, self._frow

    def parental_genotypes(self, sites, parent: str) -> np.ndarray:
        """(n, m) uint8 dosage of each individual's ``parent`` ("mother", "father") or their
        sum ("both"); rows of individuals without parents (see :attr:`has_parents`) are 0."""
        if parent not in ("mother", "father", "both"):
            raise ValueError(f"parent must be 'mother', 'father' or 'both', got {parent!r}")
        x, mrow, frow = self.parent_genotypes(sites)
        out = np.zeros((self.n, x.shape[1]), dtype=np.uint8)
        has = self.has_parents
        if parent in ("mother", "both"):
            out[has] += x[mrow[has]]
        if parent in ("father", "both"):
            out[has] += x[frow[has]]
        return out

    def block_width(self, rows: int) -> int:
        """Sites per decoded block for ``rows`` individuals."""
        return int(min(_MAX_BLOCK, max(_MIN_BLOCK, self.block_bytes // max(rows, 1))))

    def __repr__(self) -> str:
        return f"TraitContext(generation={self.generation}, n={self.n})"


# ---------------------------------------------------------------------------------------------
# One component in one generation
# ---------------------------------------------------------------------------------------------


class Evaluation:
    """The engine's view for evaluating one component (or a link) in one generation.

    Components receive this as ``ev`` in ``evaluate(ev)``. Reads are for the generation's
    individuals, in global index order.
    """

    def __init__(self, realized: "RealizedArchitecture", ctx: TraitContext, values, trait: str,
                 name: str, diag: dict, term_dot: np.ndarray | None = None) -> None:
        self.realized, self.ctx, self.values = realized, ctx, values
        self.trait, self.name = trait, name
        self.label = f"{trait}.{name}"
        self._diag = diag
        self._term_dot = term_dot

    @property
    def n(self) -> int:
        return self.ctx.n

    @property
    def generation(self) -> int:
        return self.ctx.generation

    @property
    def has_parents(self) -> np.ndarray:
        return self.ctx.has_parents

    @property
    def p0(self) -> np.ndarray:
        return self.realized.p0

    # --- genetic -------------------------------------------------------------------------------

    def effects(self) -> tuple[np.ndarray, np.ndarray]:
        """``(sites, b)`` of this (genetic) component."""
        return self.realized.effects(self.trait, self.name)

    def genotype_term_dot(self) -> np.ndarray:
        """``sum_j T_ij b_j`` from the engine's blocked decode (0 for rows without the term)."""
        return self._term_dot

    # --- values --------------------------------------------------------------------------------

    def read(self, ref: str) -> np.ndarray:
        """(n,) values of ``ref`` (an earlier trait or component) for this generation."""
        t, c = parse_ref(ref)
        v = self.values.get(t, c, individuals=self.ctx.individuals)
        if np.isnan(v).any():
            raise MissingDataError(f"{self.label}: {ref!r} is undefined for "
                                   f"{int(np.isnan(v).sum())} individuals of generation "
                                   f"{self.generation}")
        return v

    def read_parents(self, ref: str) -> tuple[np.ndarray, np.ndarray]:
        """(n,) values of ``ref`` in each individual's mother and father; NaN where there is no
        parent or the parent's value is undefined."""
        t, c = parse_ref(ref)
        if not self.has_parents.any() or not self.values.has(t, c):
            return np.full(self.n, np.nan), np.full(self.n, np.nan)
        ind = self.ctx.individuals
        return (self.values.get(t, c, ind, relation="mother"),
                self.values.get(t, c, ind, relation="father"))

    def attribute(self, name: str, allow_missing: bool = False) -> np.ndarray:
        """(n,) float64 attribute column: ``"sex"``, ``"deme"`` or an ``attrs`` key."""
        table, rows = self.ctx.table, self.ctx.rows
        if name == "sex":
            x = table.sex[rows]
        elif name == "deme":
            x = table.deme[rows]
        else:
            attrs = table.attrs
            if name not in attrs:
                raise MissingDataError(f"{self.label}: no attribute {name!r}; attributes: "
                                       f"{['sex', 'deme', *attrs]}")
            x = attrs[name][rows]
        x = np.asarray(x, dtype=np.float64)
        if not allow_missing and np.isnan(x).any():
            raise MissingDataError(f"{self.label}: attribute {name!r} is missing for "
                                   f"{int(np.isnan(x).sum())} individuals of generation "
                                   f"{self.generation}")
        return x

    def coordinates(self, attributes: tuple[str, ...] | None) -> np.ndarray:
        """(n, d) coordinates: of each individual's deme (None) or from attribute columns."""
        if attributes is None:
            coords = getattr(self.ctx, "coords", None)
            coords = self.realized.coords if coords is None else coords
            if coords is None:
                raise ValueError(f"{self.label}: Field on deme coordinates needs coords= at "
                                 "realization")
            deme = self.ctx.table.deme[self.ctx.rows]
            if deme.size and int(deme.max()) >= coords.shape[0]:
                raise ValueError(f"{self.label}: deme {int(deme.max())} has no coordinates "
                                 f"({coords.shape[0]} given)")
            return coords[deme]
        return np.column_stack([self.attribute(a) for a in attributes])

    # --- groups --------------------------------------------------------------------------------

    def group_labels(self, by: str) -> np.ndarray:
        """(n,) int64 group label of each individual (-1: none).

        Family groups get dense labels within the generation (sorted by the family key);
        individuals without parents get -1 (recorded). Persistent groups use the deme or an
        integer attribute; negative or NaN values are -1 (recorded as unlabeled).
        """
        ctx = self.ctx
        labels = np.full(self.n, -1, dtype=np.int64)
        if by in FAMILY_GROUPS:
            has = ctx.has_parents
            if has.any():
                if by == "sibship":
                    key = ctx.mother[has] * np.int64(ctx.table.n) + ctx.father[has]
                else:
                    key = (ctx.mother if by == "mother" else ctx.father)[has]
                labels[has] = np.unique(key, return_inverse=True)[1].reshape(-1)
            self.record_no_parents()
            return labels
        x = self.attribute(by, allow_missing=True)
        ok = ~np.isnan(x)
        if not np.all(x[ok] == np.round(x[ok])):
            raise ValueError(f"{self.label}: group labels from {by!r} must be integers")
        ok &= x >= 0
        labels[ok] = x[ok].astype(np.int64)
        if (~ok).any():
            self.record("unlabeled", int((~ok).sum()))
        return labels

    def group_draws(self, labels: np.ndarray, persistent: bool) -> np.ndarray:
        """(n,) N(0, 1) draw of each individual's group (0 without a label); see Group."""
        z = np.zeros(self.n)
        has = labels >= 0
        if not has.any():
            return z
        if not persistent:
            draws = self.rng("group", self.generation).standard_normal(int(labels.max()) + 1)
            z[has] = draws[labels[has]]
            return z
        uniq, inv = np.unique(labels[has], return_inverse=True)
        stored = self.realized._label_draws.setdefault(self.label, {})
        new = np.array([k for k in uniq.tolist() if k not in stored], dtype=np.int64)
        if new.size:
            for blk in np.unique(new // _LABEL_BLOCK).tolist():
                arr = self.ctx.streams.get(f"group_label:{self.label}", blk).standard_normal(_LABEL_BLOCK)
                for k in new[new // _LABEL_BLOCK == blk].tolist():
                    stored[k] = float(arr[k % _LABEL_BLOCK])
            self.record("new_labels", int(new.size))
        z[has] = np.array([stored[k] for k in uniq.tolist()])[inv.reshape(-1)]
        return z

    def field_features(self) -> dict[str, np.ndarray]:
        return self.realized._fields[self.label]

    # --- randomness, frozen parameters, diagnostics --------------------------------------------

    def rng(self, kind: str, *key: int) -> np.random.Generator:
        """The stream ``<kind>:<trait>.<component>`` at ``key``."""
        return self.ctx.streams.get(f"{kind}:{self.label}", *key)

    def frozen(self, key: str):
        """A parameter frozen earlier for this component, or None."""
        return self.realized.frozen.get(self.label, {}).get(key)

    def freeze(self, key: str, value):
        """Freeze a parameter (plain JSON value) for the life of the population; returns it."""
        self.realized.frozen.setdefault(self.label, {})[key] = value
        self._diag["frozen"][f"{self.label}.{key}"] = value
        return value

    def record(self, kind: str, value) -> None:
        """Record a diagnostic ``value`` for this component under ``kind``."""
        self._diag.setdefault(kind, {})[self.label] = value

    def record_no_parents(self) -> None:
        """Record how many individuals got 0 for lack of parents."""
        k = int((~self.ctx.has_parents).sum())
        if k:
            self.record("no_parents", k)


# ---------------------------------------------------------------------------------------------
# Realized architecture
# ---------------------------------------------------------------------------------------------


class _GeneticPlan:
    """Dense effect matrices over the union of causal sites, by genotype term."""

    def __init__(self, items: list[tuple[str, str, np.ndarray, np.ndarray]]) -> None:
        groups: dict[str, list] = {}
        for label, term, sites, b in items:
            groups.setdefault(term, []).append((label, sites, b))
        sites = [s for _, _, s, _ in items]
        self.sites = np.unique(np.concatenate(sites)) if sites else np.zeros(0, np.int64)
        self.terms: dict[str, tuple[list[str], np.ndarray]] = {}
        for term, members in groups.items():
            mat = np.zeros((self.sites.size, len(members)))
            for j, (_, s, b) in enumerate(members):
                mat[np.searchsorted(self.sites, s), j] = b
            self.terms[term] = ([lab for lab, _, _ in members], mat)


class RealizedArchitecture:
    """Sampled parameters of an architecture: the simulator's truth about effects.

    Attributes
    ----------
    spec : Architecture
        A copy of the architecture that was realized.
    p0 : (M,) float64
        Reference frequencies the effects were calibrated against. An architecture without
        traits may be given ``(M, read)`` instead, where ``read()`` returns them when first
        asked for (founders drawn on demand count them only then).
    coords : (D, d) float64 or None
        Deme coordinates for ``Field(on="deme")``.
    frozen : dict
        ``{"t.c": {key: value}}``: parameters measured in the first generation evaluated and
        then fixed (thresholds, loadings, standardizations).
    diagnostics : dict
        ``{generation: dict}``, see the module notes.
    sets : list of CorrelatedSet
    """

    def __init__(self, spec: Architecture, p0: np.ndarray, effects: dict, fields: dict,
                 coords: np.ndarray | None) -> None:
        self.spec = spec
        if isinstance(p0, tuple):
            self.n_sites, self._p0 = int(p0[0]), p0[1]
        else:
            self._p0 = p0
            self.n_sites = int(p0.shape[0])
        self.coords = coords
        self._effects = effects
        self._fields = fields
        self.frozen: dict[str, dict] = {}
        self.diagnostics: dict[int, dict] = {}
        self._label_draws: dict[str, dict[int, float]] = {}
        self.sets = spec.correlated_sets()
        self._plan()

    @property
    def p0(self) -> np.ndarray:
        if callable(self._p0):
            self._p0 = self._p0()
        return self._p0

    def _plan(self) -> None:
        own, par = [], []
        for t in self.spec.traits:
            for c in t.components:
                if isinstance(c, GeneticComponent):
                    label = f"{t.name}.{c.name}"
                    (own if c.term in _OWN_TERMS else par).append((label, c.term, *self._effects[label]))
        self._own_items, self._par_items = own, par
        self._own = _GeneticPlan(own)
        self._par = _GeneticPlan(par)

    # --- effects -------------------------------------------------------------------------------

    @property
    def genetic_labels(self) -> list[str]:
        """``"trait.component"`` of every genetic component, in declaration order."""
        return list(self._effects)

    def effects(self, trait: str, component: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(sites int64, per-allele effects float64)`` of a genetic component (read-only).

        Accepts ``(trait, component)`` or one ``"trait.component"`` label.
        """
        label = trait if component is None else f"{trait}.{component}"
        if label not in self._effects:
            raise KeyError(f"{label!r} is not a genetic component; genetic components: "
                           f"{self.genetic_labels}")
        return self._effects[label]

    def sites(self) -> np.ndarray:
        """Sorted union of all causal sites (int64)."""
        return np.union1d(self._own.sites, self._par.sites).astype(np.int64)

    @property
    def pinned(self) -> list[str]:
        """Labels of the components with ``pin=True``."""
        return [f"{t.name}.{c.name}" for t in self.spec.traits for c in t.components
                if getattr(c, "pin", False)]

    # --- evaluation ----------------------------------------------------------------------------

    def _term_dots(self, ctx: TraitContext, traits: set | None = None) -> dict[str, np.ndarray]:
        """``sum_j T_ij b_j`` of every genetic component (of ``traits``, default all) for the
        generation's individuals."""
        k = _kernels()
        track = getattr(ctx.store, "track_sites", None)
        if track is not None:  # the store carries the causal sites through meiosis as bits
            track(self.sites())
        out: dict[str, np.ndarray] = {}
        plans = [(self._own, False), (self._par, True)]
        if traits is not None:
            keep = (lambda items: [it for it in items if parse_ref(it[0])[0] in traits])
            plans = [(_GeneticPlan(keep(self._own_items)), False),
                     (_GeneticPlan(keep(self._par_items)), True)]
        for plan, parental in plans:
            if not plan.terms:
                continue
            acc = {term: np.zeros((ctx.n, len(labels))) for term, (labels, _) in plan.terms.items()}
            if not parental or ctx.has_parents.any():
                rows_self = np.arange(ctx.n, dtype=np.int64)
                width = ctx.block_width(ctx.parents.size if parental else ctx.n)
                for c0 in range(0, plan.sites.size, width):
                    block = plan.sites[c0:c0 + width]
                    if parental:
                        x, mrow, frow = ctx.parent_genotypes(block)
                    else:
                        x = ctx.genotypes(block)
                    for term, (_, mat) in plan.terms.items():
                        b = mat[c0:c0 + width]
                        if not parental:
                            k.gather_dot(x, rows_self, b, term == "het", acc[term])
                            continue
                        if term in ("parents", "mother"):
                            k.gather_dot(x, mrow, b, False, acc[term])
                        if term in ("parents", "father"):
                            k.gather_dot(x, frow, b, False, acc[term])
            for term, (labels, _) in plan.terms.items():
                for j, label in enumerate(labels):
                    out[label] = np.ascontiguousarray(acc[term][:, j])
        return out

    def evaluate(self, ctx: TraitContext, values=None, traits=None) -> None:
        """Fill the values of every trait and component for ``ctx``'s generation.

        Traits and components are evaluated in declaration order; each component's values are
        stored (``values.set_generation``) before the next is evaluated, then the trait's
        latent value (stored as ``"liability"`` when the trait has a link) and observed value
        ``y`` (component None). Diagnostics go to ``self.diagnostics[ctx.generation]``.

        ``traits`` (a name or a sequence of names) evaluates only those traits, reading the
        stored values of the others (used when a trait is added to a population after the
        fact); their diagnostics are merged into the generation's existing record.
        """
        values = ctx.values if values is None else values
        if ctx.p0.shape != self.p0.shape:
            raise ValueError("the context's p0 does not match the realized architecture's")
        g = ctx.generation
        scope = None
        if traits is not None:
            scope = {traits} if isinstance(traits, str) else set(traits)
            unknown = scope - set(self.spec.trait_names)
            if unknown:
                raise KeyError(f"no trait {sorted(unknown)}; traits: {self.spec.trait_names}")
        diag = {"generation": g, "n": ctx.n, "no_parents": {}, "missing_parent_values": {},
                "unlabeled": {}, "new_labels": {}, "pinned": {}, "frozen": {}, "deferred": {}}
        dots = self._term_dots(ctx, scope)
        for t in self.spec.traits:
            if scope is not None and t.name not in scope:
                continue
            latent = np.zeros(ctx.n)
            for c in t.components:
                label = f"{t.name}.{c.name}"
                ev = Evaluation(self, ctx, values, t.name, c.name, diag, dots.get(label))
                v = np.asarray(c.evaluate(ev), dtype=np.float64)
                if v.shape != (ctx.n,):
                    raise RuntimeError(f"{label} returned shape {v.shape}, expected ({ctx.n},)")
                if getattr(c, "pin", False):
                    v = _pin(v, c.var, ev)
                values.set_generation(t.name, c.name, ctx.rows, v)
                latent += v
            if t.link is None:
                y = latent
            else:
                values.set_generation(t.name, LIABILITY, ctx.rows, latent)
                y = t.link.apply(latent, Evaluation(self, ctx, values, t.name, LIABILITY, diag))
            values.set_generation(t.name, None, ctx.rows, y)
        if scope is not None and g in self.diagnostics:
            old = self.diagnostics[g]
            for key, entry in diag.items():
                if isinstance(entry, dict):
                    old.setdefault(key, {}).update(entry)
            return
        self.diagnostics[g] = diag

    # --- growing ------------------------------------------------------------------------------

    def add_trait(self, trait, correlations=(), *, map, founders, streams, draw_key=None,
                  prior_keys=None) -> None:
        """Add a trait to the realized architecture, in place (``Population.add_trait``).

        The new trait is appended last (it may read every existing trait); ``correlations``
        (``Correlation`` specs) may only join components of the new trait, since an existing
        component's effects are already in use. Effects and field features are drawn from
        their own named streams, so the existing traits' parameters are unchanged (checked),
        and the frozen parameters, persistent group draws and diagnostics carry over.

        ``draw_key`` (an int >= 0, default None) keys the new trait's effect and field draws:
        the same trait added with two keys has two independent draws of its effects on the same
        genomes. None is the unkeyed stream, the draw the trait would have had at construction.

        ``prior_keys`` maps the names of traits added earlier to the keys they were drawn with: the
        whole architecture is realized again, and an earlier trait keeps its effects only when it
        is drawn with its own key again.
        """
        from .architecture import Correlation, Trait

        if not isinstance(trait, Trait):
            raise TypeError("trait must be a traits.Trait")
        if trait.name in self.spec.trait_names:
            raise ValueError(f"trait {trait.name!r} already exists")
        cors = tuple(c if isinstance(c, Correlation) else Correlation(a=c[0], b=c[1], r=c[2])
                     for c in correlations)
        for cor in cors:
            for ref in (cor.a, cor.b):
                if parse_ref(ref)[0] != trait.name:
                    raise ValueError(f"correlate: {ref!r} belongs to an existing trait, whose "
                                     "effects are already drawn; a trait added after the fact can "
                                     "only correlate its own components")
        spec = Architecture(traits=self.spec.traits + (trait,),
                            correlations=self.spec.correlations + cors)
        keys = {k: v for k, v in (prior_keys or {}).items() if v is not None}
        if draw_key is not None:
            keys[trait.name] = draw_key
        new = realize(spec, map, founders, streams, coords=self.coords, draw_keys=keys or None)
        for lab, (sites, b) in self._effects.items():
            s2, b2 = new._effects[lab]
            if not (np.array_equal(sites, s2) and np.array_equal(b, b2)):
                raise RuntimeError(f"internal error: adding {trait.name!r} changed the effects "
                                   f"of {lab!r}")
        self.spec = new.spec
        self.sets = new.sets
        self._effects = new._effects
        self._fields = {**new._fields, **self._fields}
        self._plan()

    # --- persistence ---------------------------------------------------------------------------

    def state(self) -> dict:
        """Everything that defines this realized architecture (for `io.save_population`).

        Returns a dict with ``spec`` (the `Architecture`), ``p0``, ``coords``, ``effects``
        (``{"t.c": (sites, b)}``), ``fields`` (``{"t.c": {name: array}}``, the random features
        of each ``Field``), ``frozen``, ``diagnostics`` and ``label_draws`` (``{"t.c": {label:
        draw}}``, the stored persistent group draws). Arrays and dicts are the live objects; do
        not modify them. `from_state` is the inverse.
        """
        return {"spec": self.spec, "p0": self.p0, "coords": self.coords,
                "effects": dict(self._effects), "fields": dict(self._fields),
                "frozen": self.frozen, "diagnostics": self.diagnostics,
                "label_draws": self._label_draws}

    @classmethod
    def from_state(cls, state: dict) -> "RealizedArchitecture":
        """Rebuild a realized architecture from `state` output (arrays are copied read-only).

        Nothing is drawn again: the effects, field features and stored group draws are taken
        as given, so a population saved by one version of the package keeps its parameters.
        """
        spec = state["spec"]
        if not isinstance(spec, Architecture):
            spec = Architecture.from_dict(spec)
        check_architecture(spec.traits, spec.correlations, strict=True)
        p0 = _read_only(np.array(state["p0"], dtype=np.float64))
        coords = state.get("coords")
        if coords is not None:
            coords = _read_only(np.array(coords, dtype=np.float64))
        labels = [lab for lab in spec.labels()
                  if isinstance(spec.component(lab), GeneticComponent)]
        effects = {}
        for lab in labels:
            if lab not in state["effects"]:
                raise ValueError(f"state has no effects for genetic component {lab!r}")
            sites, b = state["effects"][lab]
            effects[lab] = (_read_only(np.array(sites, dtype=np.int64)),
                            _read_only(np.array(b, dtype=np.float64)))
        fields = {lab: {k: _read_only(np.array(v, dtype=np.float64)) for k, v in feats.items()}
                  for lab, feats in state.get("fields", {}).items()}
        out = cls(spec, p0, effects, fields, coords)
        out.frozen = dict(state.get("frozen") or {})
        out.diagnostics = dict(state.get("diagnostics") or {})
        out._label_draws = {lab: dict(d) for lab, d in (state.get("label_draws") or {}).items()}
        return out

    # --- truth ---------------------------------------------------------------------------------

    def truth(self, values, individuals=None, trait: str | None = None, **options):
        """The true variance decomposition for a set of individuals; see :func:`truth.truth`."""
        from .truth import truth

        return truth(self, values, individuals, trait=trait, **options)

    def __repr__(self) -> str:
        return (f"RealizedArchitecture(traits={self.spec.trait_names}, "
                f"genetic={len(self._effects)}, causal_sites={self.sites().size})")


def _pin(v: np.ndarray, var: float, ev: Evaluation) -> np.ndarray:
    """Center and rescale to exactly ``var`` (np.var); record the factor."""
    c = v - v.mean()
    sd = float(c.std())
    if sd > 0:
        factor = math.sqrt(var) / sd
        ev.record("pinned", factor)
        return c * factor
    ev.record("pinned", None)
    return c


def _deferred_p0(founders) -> np.ndarray:
    return _reference(founders)[0]


def _reference(founders) -> tuple[np.ndarray, object]:
    """Reference frequencies p0 and founder haplotypes (or None) from a founders object."""
    if isinstance(founders, FounderHaplotypes):
        return _read_only(founders.allele_freq().astype(np.float64)), founders
    freq = getattr(founders, "freq", None)
    if freq is None:
        raise TypeError("founders must be a FounderHaplotypes or have a freq attribute "
                        "(reference frequencies p0)")
    p0 = np.array(freq, dtype=np.float64)
    if p0.ndim != 1 or not np.isfinite(p0).all() or (p0 < 0).any() or (p0 > 1).any():
        raise ValueError("founders.freq must be a 1-d array of frequencies in [0, 1]")
    return _read_only(p0), getattr(founders, "haplotypes", None)


def realize(arch: Architecture, map, founders, streams, coords=None,
            draw_keys=None) -> RealizedArchitecture:
    """Sample an architecture's effects and field features (see :meth:`Architecture.realize`).

    ``draw_keys`` maps a trait name to an int >= 0 that keys the streams of that trait's effect
    sets and fields (`Streams.get(name, key)`); a trait without an entry uses the unkeyed stream.
    """
    draw_keys = dict(draw_keys or {})
    unknown = sorted(set(draw_keys) - set(arch.trait_names))
    if unknown:
        raise ValueError(f"draw_keys names unknown traits {unknown}")
    check_architecture(arch.traits, arch.correlations, strict=True)
    spec = Architecture(traits=arch.traits, correlations=arch.correlations)  # unaffected by later builds
    if coords is not None:
        coords = np.array(coords, dtype=np.float64)
        if coords.ndim != 2 or not np.isfinite(coords).all():
            raise ValueError("coords must be a finite (D, d) array")
        _read_only(coords)
    if not spec.traits and "freq" not in getattr(founders, "__dict__", {"freq": None}) \
            and hasattr(founders, "haplotypes"):
        # founders drawn on demand and nothing to calibrate: p0 is counted only if read
        if founders.n_sites != map.n_sites:
            raise ValueError(f"founders have {founders.n_sites} reference frequencies but the "
                             f"map has {map.n_sites} sites")
        return RealizedArchitecture(spec, (map.n_sites, partial(_deferred_p0, founders)), {}, {},
                                    coords)
    p0, haplotypes = _reference(founders)
    if p0.shape != (map.n_sites,):
        raise ValueError(f"founders have {p0.shape[0]} reference frequencies but the map has "
                         f"{map.n_sites} sites")
    effects = {}
    for cset in spec.correlated_sets():
        comps = [spec.component(m) for m in cset.members]
        if len(comps) == 1 and comps[0].effects is not None:
            effects[cset.members[0]] = explicit_effects(comps[0], cset.members[0], p0, haplotypes)
        else:
            key = draw_keys.get(parse_ref(cset.members[0])[0])
            rng = streams.get(cset.stream) if key is None else streams.get(cset.stream, key)
            effects.update(sample_set(cset, comps, p0, rng, haplotypes))
    effects = {lab: effects[lab] for lab in spec.labels() if lab in effects}  # declaration order
    fields = {}
    for t in spec.traits:
        for c in t.components:
            if isinstance(c, Field):
                label = f"{t.name}.{c.name}"
                if c.attributes is None:
                    if coords is None:
                        raise ValueError(f"{label}: Field(on='deme') needs the deme coordinates; "
                                         "pass coords=(D, 2) array to realize")
                    dim = coords.shape[1]
                else:
                    dim = len(c.attributes)
                key = draw_keys.get(t.name)
                rng = streams.get(f"field:{label}") if key is None \
                    else streams.get(f"field:{label}", key)
                fields[label] = c.draw_features(rng, dim)
    return RealizedArchitecture(spec, p0, effects, fields, coords)
