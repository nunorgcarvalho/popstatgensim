"""One evaluation of a mating fit: simulate a pedigree-only population, read the targets.

A `PopulationSetup` says what population a model is run in: its size per generation, the number
of generations, an optional table of per-generation target sizes (`SizeTrajectory`, taken as
given, never fitted), and either generic founders (``founders.Independent``, no structure) or a
population profile whose spec is used with its mating replaced by the model (the
``uk_1900_1970`` map, its places and birth-year model). Named **cohorts** are recruited from the
population after the run (an ascertainment profile, e.g. ``ukb_like``), for targets measured
within a cohort. Every run skips the genome and the traits (``skip="pedigree_only"``).

`measure` reads a target set on a population: the requests are grouped by quantity and cohort so
each quantity is evaluated once over all the generations its entries need (one shared
`QuantityContext` per cohort). In the fitting loop (``fast=True``) standard errors are turned off
(``se=none``) where a quantity takes the option; the final evaluation keeps them.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .targets import FitTarget, FitTargetSet

__all__ = ["PopulationSetup", "simulate", "measure", "Reading"]


@dataclass(frozen=True)
class PopulationSetup:
    """What population a mating model runs in (module notes).

    Parameters
    ----------
    n : int
        Size per generation (the founders' number, and the constant target unless
        ``target_sizes`` says otherwise).
    generations : int
        Generations run after the founders (generations ``0 .. generations`` exist).
    target_sizes : dict, optional
        Generation (``>= 1``) -> target size (`population.SizeTrajectory`); later generations
        keep the last entry. Taken as given.
    profile : str, optional
        A population profile (``"uk_1900_1970"``, ``"population:uk_1900_1970@5"``) whose spec is
        used with ``mating`` replaced by the model, ``target_sizes`` and the generations set.
    profile_params : dict, optional
        Changes to the profile's parameters (`PopulationProfile.modify`).
    spec_changes : dict, optional
        Fields of the population spec replaced after it is built (``{"birth_years": None}``).
    founders : dict, optional
        A founder spec dict for the generic population (default ``Independent(n)``).
    cohorts : dict, optional
        Name -> ``{"ascertainment": ref, "seed_offset": int}``: a cohort drawn after the run with
        `AscertainmentProfile.sample` at the population's seed plus the offset.
    """

    n: int
    generations: int
    target_sizes: Mapping[str, int] | None = None
    profile: str | None = None
    profile_params: Mapping[str, Any] | None = None
    spec_changes: Mapping[str, Any] | None = None
    founders: Mapping[str, Any] | None = None
    cohorts: Mapping[str, Mapping[str, Any]] | None = None

    def __post_init__(self):
        if int(self.n) < 2 or int(self.generations) < 1:
            raise ValueError("a setup needs n >= 2 and generations >= 1")
        if self.target_sizes is not None:
            object.__setattr__(self, "target_sizes",
                               {str(int(g)): int(s) for g, s in self.target_sizes.items()})

    def scaled(self, n: int | None = None, generations: int | None = None) -> "PopulationSetup":
        """The same setup at size ``n`` (target sizes scaled in proportion) and ``generations``."""
        n = int(self.n if n is None else n)
        ts = None
        if self.target_sizes is not None:
            f = n / int(self.n)
            ts = {g: max(2, int(round(s * f))) for g, s in self.target_sizes.items()}
        return replace(self, n=n, target_sizes=ts,
                       generations=int(self.generations if generations is None else generations))

    def to_dict(self) -> dict:
        return {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in asdict(self).items()
                if v is not None}

    @classmethod
    def from_dict(cls, d: Mapping) -> "PopulationSetup":
        return cls(**dict(d))


def simulate(setup: PopulationSetup, model, seed: int):
    """Run ``model`` (a `YearlyMating`) in ``setup`` at ``seed``; returns the `Population`."""
    from ...population.size import SizeTrajectory
    from ...simulation.population import Population

    ts = SizeTrajectory(sizes=dict(setup.target_sizes)) if setup.target_sizes else None
    if setup.profile is None:
        from ...core.spec import Spec

        if setup.founders is None:
            from ...founders import Independent

            founders = Independent(n=int(setup.n))
        else:
            from ...founders.spec import FounderSpec

            founders = FounderSpec.from_dict(dict(setup.founders))
        pop = Population(genome=None, founders=founders, mating=model, seed=int(seed),
                         skip="pedigree_only", target_sizes=ts)
        pop.run(int(setup.generations))
        return pop
    from ... import profiles
    from ...study.spec import PhaseSpec

    P = profiles.population(setup.profile)
    if setup.profile_params:
        P = P.modify(**dict(setup.profile_params))
    ps = P.spec(int(setup.n), int(seed), skip="pedigree_only")
    ps = ps.replace(mating=model, target_sizes=ts,
                    schedule=(PhaseSpec(generations=int(setup.generations)),),
                    **dict(setup.spec_changes or {}))
    return Population.from_spec(ps)


def cohort_of(setup: PopulationSetup, pop, name: str, seed: int):
    """The named cohort of ``setup`` drawn from ``pop`` (global indices)."""
    from ... import profiles

    spec = dict((setup.cohorts or {})[name])
    A = profiles.ascertainment(spec["ascertainment"])
    sc = A.sample(pop, seed=int(seed) + int(spec.get("seed_offset", 1)))
    return sc.cohort


def _takes_se(text: str) -> bool:
    from ...quantities import FUNCTIONS, parse

    q = parse(text)
    f = FUNCTIONS.get(q.get("stat"))
    return f is not None and "se" in inspect.signature(f.fn).parameters and "se" not in q


def _fast_text(text: str) -> str:
    from ...quantities import format, parse

    return format({**parse(text), "se": "none"}) if _takes_se(text) else text


@dataclass
class Reading:
    """What `measure` read: per target id, the statistic (``value``), its standard error
    (``se``, None when not computed) and the per-generation values it came from
    (``by_generation``); and per quantity group every component at every generation read
    (``tables``: ``{group: {"quantity", "cohort", "rows": [[generation, component, value,
    se], ...]}}``), so nothing measured is discarded."""

    value: dict[str, float]
    se: dict[str, float | None]
    by_generation: dict[str, dict[int, float]]
    tables: dict[str, dict]


def _rows(m) -> list[tuple[Any, Any, float, float | None]]:
    """``(generation, component, value, se)`` rows of a `Measurement`."""
    def num(v):
        return float("nan") if v is None else float(v)

    def sen(v):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    if m.index is None:
        return [(None, None, num(m.value), sen(m.se))]
    names = m.index["name"]
    names = [names] if isinstance(names, str) else list(names)
    ses = m.se if isinstance(m.se, list) else [m.se] * len(m.value)
    out = []
    for lab, v, s in zip(m.index["labels"], m.value, ses):
        lab = [lab] if len(names) == 1 else list(lab)
        g = comp = None
        rest = []
        for nm, x in zip(names, lab):
            if nm == "generation":
                g = int(x)
            else:
                rest.append(str(x))
        comp = ".".join(rest) if rest else None
        out.append((g, comp, num(v), sen(s)))
    return out


def _slope(gens: Sequence[int], vals: Sequence[float], ses) -> tuple[float, float | None]:
    g = np.asarray(gens, dtype=float)
    v = np.asarray(vals, dtype=float)
    w = (g - g.mean()) / ((g - g.mean()) ** 2).sum()
    se = None
    if ses is not None and all(s is not None for s in ses):
        se = float(np.sqrt(np.sum((w * np.asarray(ses, dtype=float)) ** 2)))
    return float(w @ v), se


def measure(pop, targets: FitTargetSet, setup: PopulationSetup, *, seed: int,
            window: int = 3, fast: bool = True, all_generations: bool = False) -> Reading:
    """Read every entry of ``targets`` on ``pop`` (run in ``setup`` at ``seed``; the seed draws
    the named cohorts). ``window``: generations averaged by default (`FitTarget`).
    ``all_generations``: also tabulate every generation of each quantity (for stability tables).
    """
    from ... import quantities as Q

    G = int(setup.generations)
    groups: dict[tuple, list[tuple[FitTarget, tuple]]] = {}
    for e in targets:
        gens = None if e.cohort is not None else e.resolved_generations(G, window)
        text = _fast_text(e.quantity) if fast else e.quantity
        groups.setdefault((text, e.cohort), []).append((e, gens))
    contexts: dict = {}
    cohorts: dict = {}
    value, se, byg, tables = {}, {}, {}, {}
    for (text, cohort), members in groups.items():
        if cohort is not None:
            if cohort not in cohorts:
                cohorts[cohort] = cohort_of(setup, pop, cohort, seed)
            ids = cohorts[cohort]
            if cohort not in contexts:
                contexts[cohort] = Q.QuantityContext(pop, ids)
            req = {"quantity": text}
        else:
            ids = None
            if None not in contexts:
                contexts[None] = Q.QuantityContext(pop, None)
            gens = sorted({g for _, gs in members for g in gs})
            if all_generations:
                gens = list(range(0, G + 1))
            req = {"quantity": text, "on": {"generation": gens}}
        m = Q.evaluate(pop, ids, [req], context=contexts[cohort])[0]
        rows = _rows(m)
        look = {(g, c): (v, s) for g, c, v, s in rows}
        key = text if cohort is None else f"{text} @ {cohort}"
        tables[key] = {"quantity": text, "cohort": cohort,
                       "rows": [[g, c, v, s] for g, c, v, s in rows]}
        for e, gens in members:
            comp = e.component

            def get(g):
                if (g, comp) in look:
                    return look[(g, comp)]
                if comp is None:
                    hits = [k for k in look if k[0] == g]
                    if len(hits) == 1:
                        return look[hits[0]]
                raise KeyError(f"target {e.id}: {e.quantity} has no component {comp!r} "
                               f"(it has {sorted({str(k[1]) for k in look})})")

            if gens is None:
                v, s = get(None)
                value[e.id], se[e.id], byg[e.id] = v, s, {}
                continue
            vs = [get(g) for g in gens]
            byg[e.id] = {int(g): v for g, (v, _) in zip(gens, vs)}
            if e.kind == "trend":
                value[e.id], se[e.id] = _slope(gens, [v for v, _ in vs],
                                               [s for _, s in vs] if not fast else None)
            else:
                value[e.id] = float(np.mean([v for v, _ in vs]))
                ss = [s for _, s in vs]
                se[e.id] = (float(np.sqrt(np.sum(np.square(ss))) / len(ss))
                            if ss and all(s is not None for s in ss) else None)
    return Reading(value, se, byg, tables)
