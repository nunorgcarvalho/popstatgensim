"""Which traits can leave the population node (integration design, section 6.1).

A study's population node is the expensive one: it runs the mating. A trait that does not drive
mating cannot change who mates with whom, so it can be simulated afterwards on the saved
population (`Population.add_trait`, whose effects and values are those the trait would have had
at construction: the unkeyed draw). `split_traits` decides, from the complete population spec
alone, which traits stay and which move to the ``traits`` node. Studies that differ only in the
moved traits then share one population node.

A trait **stays** in the population (with the reason recorded) when

* it drives mating: its name, or one of its components (``trait.component``), appears anywhere
  as a string value in a ``mating``, ``structure`` or ``deme_map`` of the population or of a
  phase, or as a key of a weighted assortment index (assortment indices, fertility, ...);
* a staying trait reads it (``Transmission``, ``Causal``, ``Group.corr_with``, ... through
  `Component.references`), because that trait cannot be evaluated without it;
* its effects are correlated with another trait's (``correlations`` across traits are drawn
  together, and `add_trait` can only correlate a new trait's own components), or it takes part
  in such a link in any way;
* it reads a trait that would be added after it (the traits are added one at a time in
  declaration order, and `add_trait` evaluates only the new trait);
* the population does not keep every generation's genotypes (a dense store that drops them):
  a trait added afterwards would have no values for the dropped generations, which a trait
  declared at construction has. Not so when the study declares ``redraw: [traits]``
  (``redraw_traits=True``): `study.complete` then resolves the retention to what the measured
  generations of the moved traits need, and the traits node computes values at those generations
  only.

Everything else moves. Existing ``added_traits`` that were added after the last phase move as
they are (their ``after`` is the number of phases); those added earlier stay, since they are
part of the history the population has.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..study.spec import AddedTrait, n_generations
from ..traits.architecture import Trait
from ..traits.components import parse_ref

__all__ = ["TraitSplit", "split_traits", "keeps_all_genotypes"]


@dataclass
class TraitSplit:
    """The outcome of `split_traits`.

    Attributes
    ----------
    population : dict
        The population spec of the population node (the staying traits and the earlier added
        traits only).
    added : list of dict
        The ``added_traits`` of the traits node, in the order they are added: the moved declared
        traits (``draw_key`` null, ``after`` the number of phases), then the existing
        ``added_traits`` that were added after the last phase.
    moved, stayed : list of str
        Declared trait names that move and stay.
    why : dict
        For each staying declared trait, why it stays.
    kept_added : list of dict
        The existing ``added_traits`` that stay in the population (added before the last phase).
    """

    population: dict
    added: list[dict] = field(default_factory=list)
    moved: list[str] = field(default_factory=list)
    stayed: list[str] = field(default_factory=list)
    why: dict[str, str] = field(default_factory=dict)
    kept_added: list[dict] = field(default_factory=list)


def keeps_all_genotypes(population: Mapping) -> bool:
    """Whether the population keeps the genotypes of every generation (so a trait added after
    the run is evaluated on all of them, as a trait declared at construction is)."""
    n_gen = n_generations(population)
    if population.get("storage") != "dense":
        return True                              # a mosaic store keeps every transmission record
    keep = population.get("keep_genotypes")
    if keep is None and "keep_last" in (population.get("storage_options") or {}):
        keep = population["storage_options"]["keep_last"]
        return keep is None or int(keep) >= n_gen
    if keep is None:
        return False                             # the dense default keeps the latest two
    return keep == "all" or int(keep) >= n_gen


def _strings(x: Any) -> Iterable[str]:
    """Every string value in a nested structure (dictionary keys are not read: a field name such
    as ``partners.q`` is not a trait)."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


def _sources(mating: Mapping | None) -> Iterable[str]:
    """The trait references of an assortment (``on``, ``female_on``, ``male_on``: a name or a
    dictionary from names to weights, whose keys are the references)."""
    a = (mating or {}).get("assortment") or {}
    for k in ("on", "female_on", "male_on"):
        v = a.get(k)
        if isinstance(v, Mapping):
            yield from v
        elif isinstance(v, str):
            yield v


def _driving(population: Mapping, names: list[str]) -> set[str]:
    matings = [population.get("mating")] + [ph.get("mating") for ph in population.get("schedule") or ()]
    blocks = [population.get(k) for k in ("mating", "structure", "deme_map")]
    for ph in population.get("schedule") or ():
        blocks += [ph.get(k) for k in ("mating", "structure", "deme_map")]
    refs = [*_strings(blocks), *(r for m in matings for r in _sources(m))]
    return {n for s in refs for n in names if s == n or s.startswith(n + ".")}


def split_traits(population: Mapping, *, redraw_traits: bool = False) -> TraitSplit:
    """Split the traits of a complete population spec (see the module notes). With
    ``redraw_traits`` the retention of the dense store is not a reason to stay (the study's
    completion resolves it to what the moved traits need)."""
    pop = copy.deepcopy(dict(population))
    # the profile a population was expanded from is provenance, not the node's identity (nor the
    # seed's): a population written out by hand with the same content is the same population
    pop.pop("profile", None)
    arch = dict(pop.get("traits") or {})
    traits = [Trait.from_dict(t) for t in arch.get("traits") or ()]
    names = [t.name for t in traits]
    n_phases = len(pop.get("schedule") or ())
    deps: dict[str, set[str]] = {}
    for t in traits:
        refs = {parse_ref(ref)[0] for c in t.components for ref, _ in c.references()}
        deps[t.name] = {r for r in refs if r != t.name}
    why: dict[str, str] = {}
    for n in _driving(pop, names):
        why[n] = "it drives mating"
    for c in arch.get("correlations") or ():
        a, b = parse_ref(c["a"])[0], parse_ref(c["b"])[0]
        if a != b:
            for n in (a, b):
                why.setdefault(n, "its effects are correlated with another trait's")
    if not redraw_traits and not keeps_all_genotypes(pop):
        why.update({n: "the population does not keep every generation's genotypes"
                    for n in names if n not in why})

    def close() -> bool:
        grew = False
        for n in list(why):
            for d in deps.get(n, ()):
                if d not in why:
                    why[d] = f"{n} reads it"
                    grew = True
        return grew

    while True:
        close()
        changed = False
        moving = [n for n in names if n not in why]
        for i, n in enumerate(moving):
            later = set(moving[i + 1:])
            if deps[n] & later:
                why[n] = "it reads a trait that would be added after it"
                changed = True
                break
        if not changed:
            break
    stay = [n for n in names if n in why]
    move = [n for n in names if n not in why]
    moved_set = set(move)

    def refs_of(corr):
        return parse_ref(corr["a"])[0], parse_ref(corr["b"])[0]

    corrs = list(arch.get("correlations") or ())
    added = [AddedTrait.from_dict({"trait": t.to_dict(), "draw_key": None, "after": n_phases,
                                    "correlations": [c for c in corrs if refs_of(c)[0] == t.name]}).to_dict()
             for t in traits if t.name in moved_set]
    keep_added, move_added = [], []
    for a in pop.get("added_traits") or ():
        (move_added if a.get("after") == n_phases else keep_added).append(a)
    arch["traits"] = [t.to_dict() for t in traits if t.name not in moved_set]
    arch["correlations"] = [c for c in corrs if refs_of(c)[0] not in moved_set
                            and refs_of(c)[1] not in moved_set]
    pop["traits"] = arch
    pop["added_traits"] = keep_added
    return TraitSplit(population=pop, added=added + move_added, moved=move, stayed=stay, why=why,
                      kept_added=keep_added)
