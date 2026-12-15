"""The fitting problem: populations, their targets, the fitted inputs and the parameter layout.

A `MatingFitProblem` is data (``to_dict`` / ``from_dict``):

* a `Parametrization` (every number of the model, `shapes`), the fitted `Input` list (shared by
  every population) and the **mode**: ``baseline`` (stability terms used) or ``deviation``
  (stability terms dropped: a deviation fit changes the inputs over generations on purpose);
* one or more `FitPopulation`: a `PopulationSetup`, a `FitTargetSet`, optional `Deviation`
  terms and population-specific fixed values;
* with several populations, each fitted input is a shared value plus a population **offset**
  (``offsets``: which inputs have them, default all), with a ridge penalty ``penalty`` on the
  offsets (transformed scale); one population has no offsets and no penalty.

The parameter vector the optimizer sees (`Layout`) is the transformed shared inputs, then the
offsets (population by population), then the deviation coefficients.

**Deviations** change an input over the generations of one population, through
`YearlyMating.overrides` (keyed by the adults' generation ``t``: the mating of generation
``t``'s adults, which makes generation ``t + 1``):

* a rule: ``linear`` (``x_t = x + c1 (t - origin)``) or ``quadratic`` (``+ c2 (t - origin)^2``)
  on the input's transformed scale, for the generations ``generations`` (default all);
* ``offsets``: ``x_t = x + d_t`` for each named generation ``t``, one coefficient each.

The baseline value ``x`` is the fitted input's (or the parametrization's fixed value). Target
sizes per generation come from the setup and are never fitted.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .evaluate import PopulationSetup
from .inputs import Input, inputs_from
from .shapes import Parametrization
from .targets import FitTargetSet

__all__ = ["Deviation", "FitPopulation", "FitSettings", "MatingFitProblem", "Layout"]


@dataclass(frozen=True)
class Deviation:
    """A per-generation change of one input in one population (module notes).

    Parameters
    ----------
    input : str
        The input changed (a name of the parametrization).
    rule : {"linear", "quadratic", "offsets"}
    generations : list of int, optional
        Adults' generations the change applies to (``offsets``: required, one coefficient each;
        rules: default every generation ``0 .. G - 1``).
    origin : int
        ``t`` at which a rule is zero.
    transform : str, optional
        Scale of the change (``log``, ``logit``, ``identity``); default the fitted input's
        transform, else ``log``.
    start, bounds, step : coefficient start values (default 0), bounds and finite-difference
        step on the transformed scale (default 0.02 per generation for rule slopes, 0.1 for
        offsets).
    """

    input: str
    rule: Literal["linear", "quadratic", "offsets"] = "linear"
    generations: tuple[int, ...] | None = None
    origin: int = 0
    transform: str | None = None
    start: tuple[float, ...] | None = None
    bounds: tuple[float, float] = (-3.0, 3.0)
    step: float | None = None

    def __post_init__(self):
        if self.rule not in ("linear", "quadratic", "offsets"):
            raise ValueError(f"deviation of {self.input}: rule is linear, quadratic or offsets")
        if self.generations is not None:
            object.__setattr__(self, "generations", tuple(int(g) for g in self.generations))
        if self.rule == "offsets" and not self.generations:
            raise ValueError(f"deviation of {self.input}: offsets need generations")
        object.__setattr__(self, "bounds", tuple(float(b) for b in self.bounds))
        if self.start is not None:
            s = tuple(float(v) for v in self.start)
            if len(s) != len(self.coefficients()):
                raise ValueError(f"deviation of {self.input}: {len(self.coefficients())} start "
                                 f"values needed, got {len(s)}")
            object.__setattr__(self, "start", s)

    def coefficients(self) -> list[str]:
        if self.rule == "linear":
            return ["slope"]
        if self.rule == "quadratic":
            return ["slope", "curvature"]
        return [f"g{t}" for t in self.generations]

    def steps(self) -> list[float]:
        if self.step is not None:
            return [float(self.step)] * len(self.coefficients())
        if self.rule == "offsets":
            return [0.1] * len(self.coefficients())
        return [0.02, 0.005][: len(self.coefficients())]

    def shift(self, coefs: Sequence[float], t: int, n_generations: int) -> float:
        """Change of the transformed input at adults' generation ``t``."""
        if self.rule == "offsets":
            return float(dict(zip(self.generations, coefs)).get(int(t), 0.0))
        gens = self.generations if self.generations is not None else range(n_generations)
        if int(t) not in gens:
            return 0.0
        d = int(t) - int(self.origin)
        out = coefs[0] * d
        if self.rule == "quadratic":
            out += coefs[1] * d * d
        return float(out)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("generations", "start", "bounds"):
            if d[k] is not None:
                d[k] = list(d[k])
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Deviation":
        return cls(**dict(d))


@dataclass(frozen=True)
class FitPopulation:
    """One population of a fit: a setup, a target set, deviations, and its own fixed values
    (input name -> value, applied before the fitted inputs, e.g. a founders' spread)."""

    name: str
    setup: PopulationSetup
    targets: FitTargetSet
    deviations: tuple[Deviation, ...] = ()
    fixed: Mapping[str, Any] | None = None

    def to_dict(self) -> dict:
        d = {"name": self.name, "setup": self.setup.to_dict(), "targets": self.targets.to_dict()}
        if self.deviations:
            d["deviations"] = [v.to_dict() for v in self.deviations]
        if self.fixed:
            d["fixed"] = dict(self.fixed)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "FitPopulation":
        return cls(name=d["name"], setup=PopulationSetup.from_dict(d["setup"]),
                   targets=FitTargetSet.from_dict(d["targets"]),
                   deviations=tuple(Deviation.from_dict(v) for v in d.get("deviations") or ()),
                   fixed=d.get("fixed"))


@dataclass(frozen=True)
class FitSettings:
    """How a fit runs.

    seeds : seeds of the common random numbers (statistics averaged over them).
    window : generations a target is averaged over by default (`FitTarget`).
    max_nfev : function evaluations of `scipy.optimize.least_squares` (Jacobians not counted).
    ftol, xtol : its stopping tolerances (loose: the objective is a simulation).
    step_scale : multiplies every input's finite-difference step.
    workers : processes evaluating in parallel (Jacobian columns and seeds).
    penalty : ridge weight on population offsets (joint fits).
    final_seeds, final_n, final_generations : the out-of-seed re-evaluation (fresh seeds, a larger
        size: default twice the fit's; generations: default the fit's).
    final : whether to run it at all.
    """

    seeds: tuple[int, ...] = (11,)
    window: int = 3
    max_nfev: int = 60
    ftol: float = 1e-3
    xtol: float = 1e-3
    step_scale: float = 1.0
    workers: int = 1
    penalty: float = 1.0
    final_seeds: tuple[int, ...] = (101, 102, 103)
    final_n: int | None = None
    final_generations: int | None = None
    final: bool = True

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        object.__setattr__(self, "final_seeds", tuple(int(s) for s in self.final_seeds))
        if not self.seeds:
            raise ValueError("at least one seed")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seeds"], d["final_seeds"] = list(self.seeds), list(self.final_seeds)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "FitSettings":
        return cls(**dict(d))


@dataclass(frozen=True)
class Param:
    """One entry of the parameter vector."""

    kind: str                      # "shared", "offset", "deviation"
    name: str                      # label in records
    input: str
    population: int | None
    deviation: int | None = None
    coef: int | None = None
    x0: float = 0.0
    lo: float = -math.inf
    hi: float = math.inf
    step: float = 0.1


class Layout:
    """The parameter vector of a problem (module notes)."""

    def __init__(self, problem: "MatingFitProblem", start: Mapping[str, float] | None = None):
        self.params: list[Param] = []
        P = problem.parametrization
        start = dict(start or {})
        for i in problem.inputs:
            v = start.get(i.name, i.start if i.start is not None else P.get(i.name))
            v = float(np.clip(float(v), *i.bounds))
            lo, hi = i.x_bounds()
            self.params.append(Param("shared", i.name, i.name, None, x0=i.x(v), lo=lo, hi=hi,
                                     step=i.x_step(v) * problem.settings.step_scale))
        npop = len(problem.populations)
        if npop > 1:
            for p, pop in enumerate(problem.populations):
                for name in problem.offset_inputs():
                    label = f"offset[{pop.name}].{name}"
                    self.params.append(Param("offset", label, name, p, x0=float(start.get(label, 0.0)),
                                             lo=-5.0, hi=5.0, step=0.1 * problem.settings.step_scale))
        for p, pop in enumerate(problem.populations):
            for d, dev in enumerate(pop.deviations):
                st = dev.start or (0.0,) * len(dev.coefficients())
                for c, (cname, step) in enumerate(zip(dev.coefficients(), dev.steps())):
                    label = f"deviation[{pop.name}].{dev.input}.{cname}"
                    self.params.append(Param("deviation", label, dev.input, p, d, c,
                                             x0=float(start.get(label, st[c])), lo=dev.bounds[0],
                                             hi=dev.bounds[1], step=step * problem.settings.step_scale))
        # clip the start inside the bounds
        self.params = [replace(q, x0=float(np.clip(q.x0, q.lo, q.hi))) for q in self.params]

    def __len__(self):
        return len(self.params)

    def names(self) -> list[str]:
        return [q.name for q in self.params]

    def x0(self) -> np.ndarray:
        return np.array([q.x0 for q in self.params])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([q.lo for q in self.params]), np.array([q.hi for q in self.params])

    def steps(self) -> np.ndarray:
        return np.array([q.step for q in self.params])

    def populations_of(self, j: int, npop: int) -> list[int]:
        """Populations whose simulation depends on parameter ``j``."""
        q = self.params[j]
        return list(range(npop)) if q.kind == "shared" else [q.population]


@dataclass(frozen=True)
class MatingFitProblem:
    """A fit (module notes)."""

    parametrization: Parametrization
    inputs: tuple[Input, ...]
    populations: tuple[FitPopulation, ...]
    mode: Literal["baseline", "deviation"] = "baseline"
    settings: FitSettings = field(default_factory=FitSettings)
    offsets: tuple[str, ...] | None = None
    name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(inputs_from(self.inputs)))
        object.__setattr__(self, "populations", tuple(self.populations))
        if self.mode not in ("baseline", "deviation"):
            raise ValueError("mode is baseline or deviation")
        if not self.populations:
            raise ValueError("a fit needs at least one population")
        names = [p.name for p in self.populations]
        if len(set(names)) != len(names):
            raise ValueError("population names repeat")
        for i in self.inputs:
            if not self.parametrization.has(i.name):
                raise ValueError(f"input {i.name!r} is not a number of the parametrization")
        for p in self.populations:
            for d in p.deviations:
                if not self.parametrization.has(d.input):
                    raise ValueError(f"population {p.name}: deviation of {d.input!r}, which is "
                                     "not a number of the parametrization")
        if self.offsets is not None:
            object.__setattr__(self, "offsets", tuple(self.offsets))
            bad = set(self.offsets) - {i.name for i in self.inputs}
            if bad:
                raise ValueError(f"offsets for inputs that are not fitted: {sorted(bad)}")

    def offset_inputs(self) -> list[str]:
        if len(self.populations) < 2:
            return []
        return list(self.offsets) if self.offsets is not None else [i.name for i in self.inputs]

    def layout(self, start: Mapping[str, float] | None = None) -> Layout:
        return Layout(self, start)

    def fitted_targets(self, p: int) -> FitTargetSet:
        """Population ``p``'s targets that enter the residuals (trend terms only in a
        baseline fit)."""
        T = self.populations[p].targets
        keep = [e for e in T if e.use == "fit" and (self.mode == "baseline" or e.kind != "trend")]
        return FitTargetSet(keep, name=T.name)

    def evaluated_targets(self, p: int) -> FitTargetSet:
        """Everything read on population ``p`` (fitted and check entries; trend terms of a
        deviation fit are left out)."""
        T = self.populations[p].targets
        keep = [e for e in T if self.mode == "baseline" or e.kind != "trend"]
        return FitTargetSet(keep, name=T.name)

    # -- the model of a population at a parameter vector ----------------------------------------

    def _input_transform(self, name: str, dev: Deviation | None = None) -> Input:
        for i in self.inputs:
            if i.name == name:
                return i
        t = (dev.transform if dev is not None and dev.transform else "log")
        return Input(name, t)

    def values(self, layout: Layout, x, p: int) -> dict[str, float]:
        """Input values (natural units) of population ``p`` at ``x`` (shared + offset)."""
        x = np.asarray(x, dtype=float)
        xs = {}
        for q, v in zip(layout.params, x):
            if q.kind == "shared":
                xs[q.input] = xs.get(q.input, 0.0) + v
            elif q.kind == "offset" and q.population == p:
                xs[q.input] = xs.get(q.input, 0.0) + v
        out = dict(self.populations[p].fixed or {})
        out.update({name: self._input_transform(name).value(v) for name, v in xs.items()})
        return out

    def model(self, layout: Layout, x, p: int):
        """The `YearlyMating` of population ``p`` at ``x`` (deviations as ``overrides``)."""
        P = self.parametrization
        pop = self.populations[p]
        vals = self.values(layout, x, p)
        base = P.build(vals)
        if not pop.deviations:
            return base
        x = np.asarray(x, dtype=float)
        coefs: dict[int, list[float]] = {}
        for q, v in zip(layout.params, x):
            if q.kind == "deviation" and q.population == p:
                coefs.setdefault(q.deviation, []).append(float(v))
        G = int(pop.setup.generations)
        base_fields = P.fields(vals)
        overrides = {}
        for t in range(G):
            change = {}
            for d, dev in enumerate(pop.deviations):
                s = dev.shift(coefs.get(d, [0.0] * len(dev.coefficients())), t, G)
                if s == 0.0:
                    continue
                tr = self._input_transform(dev.input, dev)
                cur = change.get(dev.input, vals.get(dev.input, P.get(dev.input)))
                change[dev.input] = tr.value(tr.x(cur) + s)
            if not change:
                continue
            fields = P.fields({**vals, **change})
            diff = {k: v for k, v in fields.items() if not _same(v, base_fields.get(k))}
            if diff:
                overrides[str(t)] = diff
        return base.replace(overrides=overrides or None)

    # -- data -----------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        d = {"name": self.name, "mode": self.mode,
             "parametrization": self.parametrization.to_dict(),
             "inputs": [i.to_dict() for i in self.inputs],
             "populations": [p.to_dict() for p in self.populations],
             "settings": self.settings.to_dict()}
        if self.offsets is not None:
            d["offsets"] = list(self.offsets)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "MatingFitProblem":
        return cls(parametrization=Parametrization.from_dict(d["parametrization"]),
                   inputs=tuple(inputs_from(d.get("inputs") or ())),
                   populations=tuple(FitPopulation.from_dict(p) for p in d["populations"]),
                   mode=d.get("mode", "baseline"),
                   settings=FitSettings.from_dict(d.get("settings") or {}),
                   offsets=d.get("offsets"), name=d.get("name", ""))

    def replace(self, **changes) -> "MatingFitProblem":
        return replace(self, **changes)


def _same(a, b) -> bool:
    try:
        r = a == b
        if isinstance(r, np.ndarray):
            return bool(r.all())
        return bool(r)
    except Exception:       # noqa: BLE001 - arrays of different shapes etc.
        return False
