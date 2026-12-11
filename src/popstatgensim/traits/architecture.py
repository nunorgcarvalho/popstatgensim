"""Trait architectures as specs: traits, components, links and effect correlations (section 7.1).

::

    arch = Architecture()
    arch.trait("edu",
        Additive(var=0.4, n_causal=2000),            # "additive"
        ParentalGenetic(var=0.05),                    # "parental_genetic"
        Transmission(source="edu", coef=0.15),        # "transmission": parents' mean phenotype
        Group(by="sibship", var=0.10),                # "group_sibship"
        Group(by="deme", var=0.05),                   # "group_deme"
        Noise(var=0.30),                              # "noise"
    )
    arch.trait("income", Additive(var=0.2), Causal(source="edu", coef=0.3), Noise(var=0.6))
    arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
    arch.correlate("edu.additive", "income.additive", r=0.3)

**Declaration order is evaluation order.** Within a generation a component may read any trait
or component declared before it; across generations (``Transmission``) it may read anything.
The checks run when a trait is declared and again, completely, when the architecture is built
from data or realized.

**Correlated effects.** ``correlate(a, b, r)`` puts two genetic components in one *correlated
set*: they share their causal sites and their effects are drawn jointly with correlation ``r`` on
the standardized scale. Pairwise calls build one correlation matrix per connected set (pairs not
given are 0), which must be positive semi-definite (checked when the architecture is
realized or loaded, not at each call, so a valid matrix can be built pair by pair). Within a set:

- the site selection (``n_causal``, ``sites``, ``maf_min``, ``polymorphic_only``) is unified field by field: a member
  that leaves a field at its default inherits the value set on another member; two members
  that set *different* values are an error. So ``Additive(var=.4, n_causal=2000)`` correlated with
  ``ParentalGenetic(var=.05)`` gives both the same 2000 sites;
- ``dist`` must be the same for all members, and one of ``"normal"``, ``"laplace"`` or a mixture
  (scale mixtures of normals, drawn with a shared scale per site so the correlation is exactly
  ``r``); ``"equal"``, ``"equal_symmetric"`` and ``"rademacher"`` effects cannot be correlated;
- ``alpha``, ``var`` and ``calibrate`` may differ (they scale each member separately);
- explicit ``effects`` cannot be correlated.

:class:`Architecture` is the one spec that is built incrementally: ``trait`` and ``correlate``
validate the result and update the object in place (so it is not hashable). It can also be
built in one call, ``Architecture(traits=[Trait(...), ...], correlations=[...])``, and round-trips
through ``to_dict`` / ``from_dict``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.errors import SpecError
from ..core.spec import Spec
from .components.base import LIABILITY, Component, check_name, parse_ref
from .components.genetic import GeneticComponent

__all__ = ["Link", "Threshold", "Trait", "Correlation", "Architecture", "CorrelatedSet"]


class Link(Spec, abstract=True):
    """Maps a trait's latent value (the sum of its components) to its observed value ``y``."""

    def apply(self, latent: np.ndarray, ev) -> np.ndarray:
        raise NotImplementedError


class Threshold(Link, kind="threshold"):
    """Liability threshold: ``y = 1[latent > t]``.

    ``t`` is the empirical ``1 - prevalence`` quantile of the latent value in the first
    generation evaluated, then frozen; later prevalences are outcomes.
    """

    prevalence: float

    def validate(self):
        if not 0 < self.prevalence < 1:
            raise ValueError(f"prevalence must be in (0, 1), got {self.prevalence}")

    def apply(self, latent, ev):
        t = ev.frozen("threshold")
        if t is None:
            t = ev.freeze("threshold", float(np.quantile(latent, 1.0 - self.prevalence)))
        return (latent > t).astype(np.float64)


class Trait(Spec):
    """One trait: a name, its components in evaluation order, and an optional link."""

    name: str
    components: tuple[Component, ...]
    link: Link | None = None

    def validate(self):
        check_name(self.name, "trait name")
        if not self.components:
            raise ValueError(f"trait {self.name!r} needs at least one component")
        seen = set()
        for c in self.components:
            if c.name in seen:
                raise ValueError(f"trait {self.name!r} has two components named {c.name!r}; "
                                 "give one of them a name=")
            seen.add(c.name)

    @property
    def component_names(self) -> list[str]:
        return [c.name for c in self.components]

    def component(self, name: str) -> Component:
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(f"trait {self.name!r} has no component {name!r}; it has "
                       f"{self.component_names}")


class Correlation(Spec):
    """Correlation ``r`` between the standardized effects of two genetic components."""

    a: str
    b: str
    r: float

    def validate(self):
        for ref in (self.a, self.b):
            if parse_ref(ref)[1] is None:
                raise ValueError(f"correlate needs 'trait.component' references, got {ref!r}")
        if self.a == self.b:
            raise ValueError(f"cannot correlate {self.a!r} with itself")
        if not -1.0 <= self.r <= 1.0:
            raise ValueError(f"r must be in [-1, 1], got {self.r}")


@dataclass(frozen=True)
class CorrelatedSet:
    """Genetic components drawn together (a single component is a set of one).

    Attributes
    ----------
    members : tuple of str
        ``"trait.component"`` labels in declaration order.
    corr : (k, k) float64
        Correlation of the standardized draws.
    n_causal, sites, maf_min, polymorphic_only :
        The unified site selection.
    dist :
        The common distribution.
    stream : str
        Name of the random stream the set draws from: ``"effects:" + "+".join(members)``.
    """

    members: tuple[str, ...]
    corr: np.ndarray
    n_causal: object
    sites: np.ndarray | None
    maf_min: float
    polymorphic_only: bool
    dist: object

    @property
    def stream(self) -> str:
        return "effects:" + "+".join(self.members)


# --- validation --------------------------------------------------------------------------------


def _order_error(owner: str, ref: str, problem: str) -> ValueError:
    return ValueError(
        f"{owner} reads {ref!r}, which {problem}. Declaration order is evaluation order: within "
        "a generation a component can read only traits and components declared before it "
        "(use Transmission to read the parents' values of any trait)")


def _check_references(traits, strict: bool) -> None:
    by_name = {}
    for t in traits:
        if t.name in by_name:
            raise ValueError(f"trait {t.name!r} is declared twice")
        by_name[t.name] = t

    def readable(t):  # what other components can name in a trait
        return t.component_names + ([LIABILITY] if t.link is not None else [])

    declared: dict[str, list[str]] = {}
    for t in traits:
        seen: list[str] = []
        for c in t.components:
            owner = f"{t.name}.{c.name}"
            for ref, when in c.references():
                tname, cname = parse_ref(ref)
                if when == "parents":
                    if tname not in by_name:
                        if strict:
                            raise ValueError(f"{owner} reads {ref!r}, but there is no trait "
                                             f"{tname!r}; traits: {list(by_name)}")
                        continue
                    if cname is not None and cname not in readable(by_name[tname]):
                        raise ValueError(f"{owner} reads {ref!r}, but trait {tname!r} has no "
                                         f"component {cname!r}; it has {readable(by_name[tname])}")
                    continue
                if tname == t.name:
                    if cname is None:
                        raise _order_error(owner, ref, "is this trait's own observed value "
                                           "(not complete until all its components are)")
                    if cname not in seen:
                        problem = ("is declared after it" if cname in t.component_names
                                   else f"does not exist (trait {t.name!r} has {t.component_names})")
                        raise _order_error(owner, ref, problem)
                elif tname in declared:
                    if cname is not None and cname not in declared[tname]:
                        raise ValueError(f"{owner} reads {ref!r}, but trait {tname!r} has no "
                                         f"component {cname!r}; it has {declared[tname]}")
                elif tname in by_name:
                    raise _order_error(owner, ref, f"belongs to trait {tname!r}, declared after "
                                       f"{t.name!r}")
                else:
                    raise _order_error(owner, ref, f"is not a trait declared before {t.name!r} "
                                       f"(those are {list(declared)})")
            seen.append(c.name)
        declared[t.name] = seen + ([LIABILITY] if t.link is not None else [])


def _site_set(sites) -> np.ndarray:
    return np.flatnonzero(sites) if sites.dtype == np.bool_ else np.unique(sites)


def correlated_sets(traits, correlations, check_psd: bool = True) -> list[CorrelatedSet]:
    """Group every genetic component into its correlated set, checking the set rules.

    Returns the sets in declaration order of their first member (singletons included).
    ``check_psd=False`` skips the positive semi-definiteness check (the builder's, since a valid
    matrix built pair by pair can pass through invalid intermediate states).
    """
    comps: dict[str, GeneticComponent] = {}
    for t in traits:
        for c in t.components:
            if isinstance(c, GeneticComponent):
                comps[f"{t.name}.{c.name}"] = c
    labels = list(comps)
    index = {lab: i for i, lab in enumerate(labels)}
    parent = list(range(len(labels)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = {}
    for cor in correlations:
        for ref in (cor.a, cor.b):
            if ref not in comps:
                tname, cname = parse_ref(ref)
                if not any(t.name == tname and cname in t.component_names for t in traits):
                    raise ValueError(f"correlate: {ref!r} is not a component of the architecture")
                raise ValueError(f"correlate: {ref!r} is not a genetic component (Additive, "
                                 "Dominance or ParentalGenetic)")
            if comps[ref].effects is not None:
                raise ValueError(f"correlate: {ref!r} has explicit effects, which cannot be "
                                 "drawn jointly")
        key = tuple(sorted((cor.a, cor.b)))
        if key in pairs:
            raise ValueError(f"correlate: {key[0]!r} and {key[1]!r} are already correlated "
                             f"(r={pairs[key]})")
        pairs[key] = cor.r
        parent[find(index[cor.a])] = find(index[cor.b])

    groups: dict[int, list[str]] = {}
    for lab in labels:
        groups.setdefault(find(index[lab]), []).append(lab)
    out = []
    for members in groups.values():  # dict order: declaration order of the first member
        k = len(members)
        corr = np.eye(k)
        for i in range(k):
            for j in range(i + 1, k):
                r = pairs.get(tuple(sorted((members[i], members[j]))), 0.0)
                corr[i, j] = corr[j, i] = r
        cs = [comps[m] for m in members]
        if k > 1:
            dists = {repr(c.dist) for c in cs}
            if len(dists) > 1:
                raise ValueError(
                    "correlate: correlated components draw their effects jointly and need the "
                    "same dist; " + ", ".join(f"{m} has {c.dist!r}" for m, c in zip(members, cs)))
            if cs[0].dist in ("equal", "equal_symmetric", "rademacher"):
                raise ValueError(f"correlate: dist {cs[0].dist!r} has no spread to correlate; "
                                 "use 'normal', 'laplace' or a mixture")
            low = float(np.linalg.eigvalsh(corr).min())
            if check_psd and low < -1e-9:
                raise ValueError(
                    f"correlate: the correlation matrix of {list(members)} is not positive "
                    f"semi-definite (smallest eigenvalue {low:.3g}); pairs not given are 0:\n"
                    f"{np.array2string(corr, precision=3)}")
        selection = {}
        for fname, unset in (("n_causal", None), ("sites", None), ("maf_min", 0.0), ("polymorphic_only", True)):
            chosen, who = unset, None
            for m, c in zip(members, cs):
                v = getattr(c, fname)
                if v is None or (unset is not None and v == unset):
                    continue
                if who is None:
                    chosen, who = v, m
                    continue
                same = (np.array_equal(_site_set(v), _site_set(chosen)) if fname == "sites"
                        else v == chosen and type(v) is type(chosen))
                if not same:
                    shown = (lambda x: f"<{x.dtype} array of {x.size}>") if fname == "sites" else repr
                    raise ValueError(
                        f"correlate: correlated components share one causal set, but {who} has "
                        f"{fname}={shown(chosen)} and {m} has {fname}={shown(v)}; set {fname} on "
                        "one of them (the others inherit it) or set it equal")
            selection[fname] = chosen
        corr.setflags(write=False)
        out.append(CorrelatedSet(members=tuple(members), corr=corr, dist=cs[0].dist, **selection))
    return out


def check_architecture(traits, correlations, strict: bool = True) -> None:
    """All architecture-level checks.

    ``strict=False`` (the builders) allows Transmission references to traits not declared yet and
    defers the positive semi-definiteness check of effect correlations; both are checked when the
    architecture is constructed, loaded or realized.
    """
    _check_references(traits, strict)
    correlated_sets(traits, correlations, check_psd=strict)


def _checked(traits, correlations) -> None:
    """The builders' check, raising SpecError like spec construction does."""
    try:
        check_architecture(traits, correlations, strict=False)
    except ValueError as e:
        err = SpecError(f"Architecture: {e}")
        err.loc, err.detail = "Architecture", str(e)
        raise err from None


# --- the architecture ---------------------------------------------------------------------------


class Architecture(Spec):
    """Traits (in evaluation order) and effect correlations; see the module docstring."""

    traits: tuple[Trait, ...] = ()
    correlations: tuple[Correlation, ...] = ()

    __hash__ = None  # built in place by trait() and correlate()

    def validate(self):
        check_architecture(self.traits, self.correlations, strict=True)

    # --- building ------------------------------------------------------------------------------

    def trait(self, name: str, *components: Component, link: Link | None = None) -> "Architecture":
        """Declare a trait with its components in evaluation order; returns ``self``.

        A ``Transmission`` may name a trait declared later; that reference is checked when the
        architecture is realized.
        """
        new = Trait(name=name, components=components, link=link)
        traits = self.traits + (new,)
        _checked(traits, self.correlations)
        object.__setattr__(self, "traits", traits)
        return self

    def correlate(self, a: str, b: str, r: float) -> "Architecture":
        """Correlate the effects of two genetic components (``"trait.component"``); returns ``self``."""
        cor = Correlation(a=a, b=b, r=r)
        correlations = self.correlations + (cor,)
        _checked(self.traits, correlations)
        object.__setattr__(self, "correlations", correlations)
        return self

    # --- lookup --------------------------------------------------------------------------------

    @property
    def trait_names(self) -> list[str]:
        return [t.name for t in self.traits]

    def __getitem__(self, name: str) -> Trait:
        for t in self.traits:
            if t.name == name:
                return t
        raise KeyError(f"no trait {name!r}; traits: {self.trait_names}")

    def component(self, label: str) -> Component:
        """The component ``"trait.component"``."""
        tname, cname = parse_ref(label)
        if cname is None:
            raise KeyError(f"{label!r} names a trait, not a component")
        return self[tname].component(cname)

    def labels(self) -> list[str]:
        """Every ``"trait.component"`` label, in evaluation order."""
        return [f"{t.name}.{c.name}" for t in self.traits for c in t.components]

    def correlated_sets(self) -> list[CorrelatedSet]:
        """Genetic components grouped into the sets that are drawn together."""
        return correlated_sets(self.traits, self.correlations)

    # --- realization ---------------------------------------------------------------------------

    def realize(self, map, founders, streams, coords=None):
        """Sample effect sizes and field features: returns a :class:`RealizedArchitecture`.

        Parameters
        ----------
        map : GenomeMap
        founders : Founders, FounderHaplotypes, or any object with ``freq`` (M,) reference
            frequencies p0 and ``haplotypes`` (a FounderHaplotypes; needed only for
            ``calibrate="realized"``). A bare FounderHaplotypes uses its allele frequencies.
        streams : Streams
        coords : (D, 2) array, optional
            Deme coordinates, needed by ``Field(on="deme")``.
        """
        from .engine import realize

        return realize(self, map, founders, streams, coords=coords)
