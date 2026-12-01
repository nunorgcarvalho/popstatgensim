"""The true variance decomposition of a set of individuals (design section 7.3).

``truth(realized, values, individuals)`` reads the stored component values (no genotype decode,
unless genic variances at the individuals' current frequencies are asked for) and returns a
:class:`Truth` record. The common questions are one attribute (and key) away::

    t = realized.truth(values, individuals)
    t.h2["edu"]                      # true narrow-sense h2: Var(g_add) / Var(latent)
    t.var_A_direct["edu"]            # realized variance of the direct additive components
    t.genic["edu.additive"]         # genic variance sum 2 p0 (1 - p0) b^2 of one component
    t.rg["edu", "income"]            # genetic correlation (either order)
    t.share["edu.group_deme"]        # Var(component) / Var(latent)
    t.cov_share["edu.additive", "edu.group_deme"]   # 2 Cov / Var(latent), the covariance's share

Definitions
-----------
- Variances and covariances are population moments over the individuals (``ddof=0``, as
  everywhere in the simulator).
- ``latent`` is the sum of a trait's components (its ``liability`` with a link; ``y`` itself
  otherwise). Shares are of ``Var(latent)``, and ``sum(share) + sum(cov_share) = 1`` exactly
  for each trait.
- ``g`` of a trait is the genetic value of the individual's own genotype, whatever its form
  (D-0038): the sum of its components tagged ``in_g`` (``Additive``, ``Dominance``, and an
  ``Interaction`` or ``Causal`` whose inputs are all functions of the own genotype; see
  :func:`~popstatgensim.traits.components.base.g_components`), plus ``coef`` times the same of
  every ``Causal`` source, recursively. Parental genetic effects and transmission act through
  relatives and are not part of ``g``; neither is anything read through a nonlinear link.
- ``g_add`` is the additive part of ``g``: its ``Additive`` components (through ``Causal``
  weights). The per-allele effects (``effects_A``), the genic variances and ``rg`` describe
  ``g_add``. ``h2 = Var(g_add) / Var(latent)`` (narrow sense), ``h2_direct`` uses the trait's own
  ``Additive`` components only, and ``H2 = Var(g) / Var(latent)`` (broad sense).
- ``e`` of a trait is its latent value minus ``g`` (``e := latent - g``, before any link), so
  ``latent = g + e`` holds by construction (psgw's ``eq:additive-pheno-y``). It therefore holds
  everything that is not a function of the own genotype: environmental, covariate and
  transmission components, parental (indirect) genetic effects, and interactions with an
  environmental component. Whether ``e`` is a function of environmental information only is a
  property of the architecture (checked by the structural predicates), not of this label.
- ``D_total`` is the same for ``Dominance`` (a part of ``g``, not of ``g_add``).
- ``genic`` variances are ``sum_j v_j b_j^2`` with the component's genic weight ``v_j``
  (``2 p (1 - p)`` for additive effects) at ``p0`` or, with ``current_freq=True``, at the
  individuals' allele frequencies; ``genic_var_A`` is that of ``g``'s per-allele effects.
  They use the realized per-allele effects, before any ``pin`` rescaling.
- ``rg`` is the realized correlation of two traits' ``g_add``; ``rg_genic`` the correlation
  of their per-allele effects weighted by ``2 p0 (1 - p0)``.
- ``relatives[class][label]`` is the correlation of a value between members of the pairs of a
  relationship class (``"mates"`` gives mates), from a ``Pedigree``; symmetric classes use
  both orders of each pair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.errors import MissingDataError
from .components.base import LIABILITY, g_components, parse_ref
from .components.genetic import Additive, Dominance
from .components.relational import Causal

__all__ = ["Truth", "PairDict", "truth", "additive_parts", "additive_effects", "g_parts"]

class PairDict(dict):
    """A dict keyed by pairs ``(a, b)`` in which ``(b, a)`` finds the same entry."""

    def __missing__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and dict.__contains__(self, key[::-1]):
            return dict.__getitem__(self, key[::-1])
        raise KeyError(key)

    def __contains__(self, key) -> bool:
        return dict.__contains__(self, key) or (
            isinstance(key, tuple) and len(key) == 2 and dict.__contains__(self, key[::-1]))

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def _json(v):
    if isinstance(v, dict):
        return {("~".join(k) if isinstance(k, tuple) else k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json(v.tolist())
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


@dataclass
class Truth:
    """True moments of a set of individuals; see the module notes for every definition.

    Per-trait dicts are keyed by trait name, per-component dicts by ``"trait.component"``, and
    pair dicts (:class:`PairDict`) by a pair of either, in either order.

    ``effects_A[trait]`` is ``(sites, b)``: the per-allele effects of the trait's ``g_add``
    (int64 global sites, float64 effects per copy of allele ``"A"``, on the trait's scale), so
    ``g_add = sum_j b_j (x_j - 2 p0_j)``. ``p0`` is the (M,) reference frequency vector those
    values are centered on (the realized architecture's array, not a copy).
    """

    n: int
    generations: list[int]
    traits: list[str]
    labels: list[str]                  # columns of cov: components, liability, g, g_add, e, y (= "t")
    cov: np.ndarray                    # (L, L), ddof=0
    mean: dict[str, float]
    var: dict[str, float]              # label -> variance
    var_y: dict[str, float]            # trait -> Var(y)
    var_latent: dict[str, float]       # trait -> Var(sum of components)
    share: dict[str, float]            # "t.c" -> Var(c) / Var(latent)
    cov_share: PairDict                # ("t.c1", "t.c2") -> 2 Cov / Var(latent)
    h2: dict[str, float]
    h2_direct: dict[str, float]
    H2: dict[str, float]               # Var(g) / Var(latent)
    var_A: dict[str, float]            # Var(g_add)
    var_g: dict[str, float]            # Var(g)
    var_A_direct: dict[str, float]     # Var(own Additive components)
    var_D: dict[str, float]            # Var(D_total)
    genic: dict[str, float]            # "t.c" -> genic variance at p0 (genetic components)
    genic_var_A: dict[str, float]      # trait -> genic variance of g_add at p0
    rg: PairDict                       # (t1, t2) -> Corr(g_add_1, g_add_2)
    rg_genic: PairDict                 # (t1, t2) -> genic correlation at p0
    pinned: list[str]
    effects: dict[str, tuple[np.ndarray, np.ndarray]] = field(repr=False)
    genic_current: dict[str, float] | None = None
    genic_var_A_current: dict[str, float] | None = None
    relatives: dict[str, dict[str, float]] = field(default_factory=dict)
    n_pairs: dict[str, int] = field(default_factory=dict)
    effects_A: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)
    p0: np.ndarray | None = field(default=None, repr=False)

    @property
    def corr(self) -> np.ndarray:
        """(L, L) correlation matrix of :attr:`labels` (NaN where a variance is 0)."""
        sd = np.sqrt(np.diag(self.cov))
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.cov / np.outer(sd, sd)

    def covariance(self, a: str, b: str) -> float:
        """Cov of two labels (``"t.c"``, ``"t.g"``, ``"t.g_add"``, ``"t.liability"`` or ``"t"`` for y)."""
        return float(self.cov[self.labels.index(a), self.labels.index(b)])

    def to_dict(self, effects: bool = False) -> dict:
        """Plain-JSON form (pair keys joined with ``~``, NaN as None); effects (``effects``,
        ``effects_A``, ``p0``) only on request."""
        out = {}
        for name in self.__dataclass_fields__:
            if name in ("effects", "effects_A", "p0") and not effects:
                continue
            out[name] = _json(getattr(self, name))
        return out


def _resolve_individuals(table, individuals) -> np.ndarray:
    if individuals is None:
        rows = table.generation_slice(-1)
        return np.arange(rows.start, rows.stop, dtype=np.int64)
    if isinstance(individuals, slice):
        return np.arange(table.n, dtype=np.int64)[individuals]
    a = np.asarray(individuals)
    if a.dtype == np.bool_:
        return np.flatnonzero(a).astype(np.int64)
    return a.astype(np.int64).reshape(-1)


def _in_g(arch) -> set:
    return g_components({t.name: list(t.components) for t in arch.traits},
                        {t.name: t.link for t in arch.traits})


def _linear_parts(arch, ref: str, kind) -> dict[str, float]:
    """Weights of the leaf components making up ``ref`` linearly. ``kind`` is a class or tuple of
    classes (e.g. Additive or Dominance), or a set of ``(trait, component)`` pairs (``in_g``)."""
    t, c = parse_ref(ref)
    trait = arch[t]
    if c is None and trait.link is not None:
        return {}                                          # y through a nonlinear link
    if c is None or c == LIABILITY:
        out: dict[str, float] = {}
        for comp in trait.components:
            for k, w in _linear_parts(arch, f"{t}.{comp.name}", kind).items():
                out[k] = out.get(k, 0.0) + w
        return out
    comp = trait.component(c)
    if isinstance(comp, Causal):
        return {k: comp.coef * w for k, w in _linear_parts(arch, comp.source, kind).items()}
    if isinstance(kind, (set, frozenset)):
        return {ref: 1.0} if (t, c) in kind else {}
    return {ref: 1.0} if isinstance(comp, kind) else {}


def _combined_effects(realized, weights: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Per-allele effects of a weighted sum of genetic components, on the union of their sites."""
    if not weights:
        return np.zeros(0, np.int64), np.zeros(0)
    parts = [realized.effects(lab) for lab in weights]
    sites = np.unique(np.concatenate([s for s, _ in parts]))
    b = np.zeros(sites.size)
    for (s, e), w in zip(parts, weights.values()):
        b[np.searchsorted(sites, s)] += w * e
    return sites, b


def additive_parts(arch, trait: str) -> dict[str, float]:
    """``{"t.c": weight}``: the additive components whose weighted sum is ``g_add`` of ``trait``."""
    return _linear_parts(arch, f"{trait}.{LIABILITY}", Additive)


def g_parts(arch, trait: str) -> dict[str, float]:
    """``{"t.c": weight}``: the ``in_g`` components whose weighted sum is ``g`` of ``trait``."""
    return _linear_parts(arch, f"{trait}.{LIABILITY}", _in_g(arch))


def additive_effects(realized, trait: str) -> tuple[np.ndarray, np.ndarray]:
    """``(sites, b)``: per-allele effects of ``g_add`` of ``trait`` (``Truth.effects_A[trait]``)."""
    return _combined_effects(realized, additive_parts(realized.spec, trait))


def _current_freq(store, individuals: np.ndarray, sites: np.ndarray, block: int = 4096) -> np.ndarray:
    p = np.empty(sites.size)
    for c0 in range(0, sites.size, block):
        x = store.genotypes(individuals, sites[c0:c0 + block])
        p[c0:c0 + block] = x.sum(axis=0, dtype=np.int64) / (2.0 * individuals.size)
    return p


def _pair_corr(v: np.ndarray, a: np.ndarray, b: np.ndarray, symmetric: bool) -> float:
    x, y = v[a], v[b]
    if symmetric:
        x, y = np.concatenate([x, y]), np.concatenate([y, x])
    if x.size < 2:
        return math.nan
    xc, yc = x - x.mean(), y - y.mean()
    den = math.sqrt(float(xc @ xc) * float(yc @ yc))
    return float(xc @ yc) / den if den > 0 else math.nan


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else math.nan


def truth(realized, values, individuals=None, trait=None, *, store=None,
          current_freq: bool = False, pedigree=None, relatives=()) -> Truth:
    """The true variance decomposition of ``individuals``.

    Parameters
    ----------
    realized : RealizedArchitecture
    values : TraitValues
        Holding every trait's components for the individuals.
    individuals : array of global indices, bool mask, slice, or None
        None: the latest generation of ``values.table``.
    trait : str or sequence of str, optional
        Restrict the report to these traits (values of upstream traits are still read).
    store : GenomeStore, optional
        Needed for ``current_freq``.
    current_freq : bool
        Also give genic variances at the individuals' allele frequencies (decodes the causal
        sites once, in blocks).
    pedigree : Pedigree, optional
    relatives : sequence of str
        Relationship classes (names in ``population.relations``) whose pair correlations to report.

    Returns
    -------
    Truth
    """
    arch = realized.spec
    table = values.table
    ind = _resolve_individuals(table, individuals)
    if ind.size == 0:
        raise ValueError("truth needs at least one individual")
    scope = arch.trait_names if trait is None else ([trait] if isinstance(trait, str) else list(trait))
    for t in scope:
        arch[t]  # KeyError for unknown traits

    def column(t: str, c: str | None) -> np.ndarray:
        try:
            v = values.get(t, c, individuals=ind)
        except MissingDataError as e:
            raise MissingDataError(f"truth: {e}") from None
        if np.isnan(v).any():
            what = t if c is None else f"{t}.{c}"
            raise MissingDataError(f"truth: {what} is undefined for {int(np.isnan(v).sum())} of "
                                   "the individuals (were their generations evaluated?)")
        return v

    cache: dict[str, np.ndarray] = {}

    def value(label: str) -> np.ndarray:
        if label not in cache:
            t, c = parse_ref(label)
            cache[label] = column(t, c)
        return cache[label]

    def combine(weights: dict[str, float]) -> np.ndarray:
        out = np.zeros(ind.size)
        for lab, w in weights.items():
            out += w * value(lab)
        return out

    labels, cols = [], []
    add_w, dom_w, direct_w, g_w = {}, {}, {}, {}
    in_g = _in_g(arch)
    for t in scope:
        tr = arch[t]
        for c in tr.components:
            labels.append(f"{t}.{c.name}")
            cols.append(value(f"{t}.{c.name}"))
        if tr.link is not None:
            labels.append(f"{t}.{LIABILITY}")
            cols.append(value(f"{t}.{LIABILITY}"))
        add_w[t] = _linear_parts(arch, f"{t}.{LIABILITY}", Additive)
        dom_w[t] = _linear_parts(arch, f"{t}.{LIABILITY}", Dominance)
        direct_w[t] = {f"{t}.{c.name}": 1.0 for c in tr.components if isinstance(c, Additive)}
        g_w[t] = _linear_parts(arch, f"{t}.{LIABILITY}", in_g)
        g_col = combine(g_w[t])
        labels.append(f"{t}.g")
        cols.append(g_col)
        labels.append(f"{t}.g_add")
        cols.append(combine(add_w[t]))
        labels.append(f"{t}.e")
        cols.append(value(f"{t}.{LIABILITY}" if tr.link is not None else t) - g_col)
        labels.append(t)
        cols.append(value(t))
    x = np.column_stack(cols)
    mu = x.mean(axis=0)
    xc = x - mu
    cov = xc.T @ xc / ind.size
    pos = {lab: i for i, lab in enumerate(labels)}
    var = {lab: float(cov[i, i]) for i, lab in enumerate(labels)}

    var_y, var_latent, share, cov_share = {}, {}, {}, PairDict()
    h2, h2_direct, H2, var_A, var_g, var_A_direct, var_D = {}, {}, {}, {}, {}, {}, {}
    for t in scope:
        tr = arch[t]
        comps = [f"{t}.{c.name}" for c in tr.components]
        idx = [pos[c] for c in comps]
        vl = float(cov[np.ix_(idx, idx)].sum())             # Var(sum of components)
        var_latent[t], var_y[t] = vl, var[t]
        for i, a in enumerate(comps):
            share[a] = _ratio(var[a], vl)
            for b in comps[i + 1:]:
                cov_share[(a, b)] = _ratio(2.0 * float(cov[pos[a], pos[b]]), vl)
        a_tot = xc[:, pos[f"{t}.g_add"]]
        d_tot = combine(dom_w[t])
        d_tot = d_tot - d_tot.mean()
        a_dir = combine(direct_w[t])
        var_A[t] = float(a_tot @ a_tot) / ind.size
        var_D[t] = float(d_tot @ d_tot) / ind.size
        var_A_direct[t] = float(np.var(a_dir))
        h2[t] = _ratio(var_A[t], vl)
        h2_direct[t] = _ratio(var_A_direct[t], vl)
        var_g[t] = var[f"{t}.g"]
        H2[t] = _ratio(var_g[t], vl)

    p0 = realized.p0
    genetic = [lab for lab in realized.genetic_labels if parse_ref(lab)[0] in scope]
    effects = {lab: realized.effects(lab) for lab in genetic}
    genic = {}
    for lab in genetic:
        s, b = effects[lab]
        genic[lab] = float(arch.component(lab).genic_weight(p0[s]) @ (b * b))
    tot = {t: _combined_effects(realized, add_w[t]) for t in scope}
    genic_var_A = {t: float((2 * p0[s] * (1 - p0[s])) @ (b * b)) for t, (s, b) in tot.items()}

    genic_current = genic_var_A_current = None
    if current_freq:
        if store is None:
            raise ValueError("current_freq=True needs store= (to decode the causal sites)")
        all_sites = np.unique(np.concatenate([np.zeros(0, np.int64)] + [effects[lab][0] for lab in genetic]
                                             + [s for s, _ in tot.values()]))
        p_all = np.zeros(p0.shape[0])
        p_all[all_sites] = _current_freq(store, ind, all_sites)
        genic_current = {}
        for lab in genetic:
            s, b = effects[lab]
            genic_current[lab] = float(arch.component(lab).genic_weight(p_all[s]) @ (b * b))
        genic_var_A_current = {t: float((2 * p_all[s] * (1 - p_all[s])) @ (b * b))
                               for t, (s, b) in tot.items()}

    rg, rg_genic = PairDict(), PairDict()
    for i, t1 in enumerate(scope):
        for t2 in scope[i + 1:]:
            a1, a2 = pos[f"{t1}.g_add"], pos[f"{t2}.g_add"]
            rg[(t1, t2)] = _ratio(float(cov[a1, a2]), math.sqrt(cov[a1, a1] * cov[a2, a2]))
            (s1, b1), (s2, b2) = tot[t1], tot[t2]
            u = np.union1d(s1, s2)
            e1, e2 = np.zeros(u.size), np.zeros(u.size)
            e1[np.searchsorted(u, s1)] = b1
            e2[np.searchsorted(u, s2)] = b2
            w = 2 * p0[u] * (1 - p0[u])
            rg_genic[(t1, t2)] = _ratio(float(w @ (e1 * e2)),
                                        math.sqrt(float(w @ (e1 * e1)) * float(w @ (e2 * e2))))

    rel, n_pairs = {}, {}
    if relatives:
        if pedigree is None:
            raise ValueError("relatives needs pedigree= (a population.Pedigree)")
        from ..population.relations import enumerate_relation, get_relation

        order = np.argsort(ind, kind="stable")
        sorted_ind = ind[order]
        for cls in relatives:
            pairs = enumerate_relation(pedigree, cls, ind)
            a = order[np.searchsorted(sorted_ind, pairs[:, 0])]
            b = order[np.searchsorted(sorted_ind, pairs[:, 1])]
            n_pairs[cls] = int(pairs.shape[0])
            rel[cls] = {lab: _pair_corr(x[:, i], a, b, get_relation(cls).symmetric)
                        for i, lab in enumerate(labels)}

    generations = sorted(set(np.asarray(table.generation)[ind].tolist()))
    return Truth(n=int(ind.size), generations=generations, traits=scope, labels=labels, cov=cov,
                 mean={lab: float(mu[i]) for i, lab in enumerate(labels)}, var=var,
                 var_y=var_y, var_latent=var_latent, share=share, cov_share=cov_share, h2=h2,
                 h2_direct=h2_direct, H2=H2, var_A=var_A, var_g=var_g, var_A_direct=var_A_direct, var_D=var_D,
                 genic=genic, genic_var_A=genic_var_A, rg=rg, rg_genic=rg_genic,
                 pinned=[p for p in realized.pinned if parse_ref(p)[0] in scope],
                 effects=effects, genic_current=genic_current,
                 genic_var_A_current=genic_var_A_current, relatives=rel, n_pairs=n_pairs,
                 effects_A=tot, p0=p0)
