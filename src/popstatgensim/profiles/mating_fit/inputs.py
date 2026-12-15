"""Fitted inputs: which numbers of a `Parametrization` a fit varies, on what scale, within what.

An `Input` names a number of the parametrization (``propensity_first.peak``), a transform
(``log``, ``logit`` or ``identity``) on which the optimizer works, bounds and a start value (in
the input's own units) and the finite-difference step on the transformed scale. Every other
number of the parametrization is fixed. An input set is data::

    inputs:
      - {name: propensity_first.peak, transform: logit, bounds: [0.02, 0.6], start: 0.14}
      - {name: male_age_shift, transform: log, bounds: [0.5, 6.0]}     # start: the current value

`default_inputs` mirrors the prototype's 13 fitted inputs (thesisMgr
notes/teaching/sims/explore/mating_model/fit.py ``FREE``) on the default parametrization.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np

__all__ = ["Input", "TRANSFORMS", "default_inputs", "inputs_from", "to_x", "from_x"]

TRANSFORMS = ("log", "logit", "identity")


def _fwd(t: str, v: float) -> float:
    if t == "log":
        return math.log(v)
    if t == "logit":
        return math.log(v / (1 - v))
    return float(v)


def _inv(t: str, x: float) -> float:
    if t == "log":
        return math.exp(x)
    if t == "logit":
        return 1.0 / (1.0 + math.exp(-x))
    return float(x)


@dataclass(frozen=True)
class Input:
    """One fitted input (module notes). ``bounds`` None is the transform's whole range (``log``:
    above 0; ``logit``: 0 to 1; ``identity``: any). ``start`` None takes the parametrization's
    value; ``step`` None is the relative step ``0.1 max(1, |x|)`` on the transformed scale."""

    name: str
    transform: str = "log"
    bounds: tuple[float, float] | None = None
    start: float | None = None
    step: float | None = None
    note: str = ""

    def __post_init__(self):
        if self.transform not in TRANSFORMS:
            raise ValueError(f"input {self.name}: transform is one of {TRANSFORMS}, got "
                             f"{self.transform!r}")
        b = self.bounds
        if b is None:
            b = {"log": (0.0, math.inf), "logit": (0.0, 1.0)}.get(self.transform, (-math.inf, math.inf))
        lo, hi = (float(v) for v in b)
        object.__setattr__(self, "bounds", (lo, hi))
        if not lo < hi:
            raise ValueError(f"input {self.name}: bounds must be (low, high) with low < high")
        if self.transform == "log" and lo < 0:
            raise ValueError(f"input {self.name}: a log input needs bounds >= 0")
        if self.transform == "logit" and (lo < 0 or hi > 1):
            raise ValueError(f"input {self.name}: a logit input needs bounds within [0, 1]")
        if self.start is not None and not lo <= float(self.start) <= hi:
            raise ValueError(f"input {self.name}: start {self.start} outside bounds {self.bounds}")

    def x(self, v: float) -> float:
        """The transformed value of ``v``."""
        return _fwd(self.transform, float(v))

    def value(self, x: float) -> float:
        """The input's value at transformed ``x``."""
        return _inv(self.transform, float(x))

    def x_bounds(self) -> tuple[float, float]:
        """Bounds on the transformed scale (open ends kept a hair inside 0 and 1 for logit)."""
        lo, hi = self.bounds
        if self.transform == "log":
            return (math.log(lo) if lo > 0 else -math.inf, math.log(hi) if math.isfinite(hi) else math.inf)
        if self.transform == "logit":
            return (_fwd("logit", lo) if lo > 0 else -math.inf, _fwd("logit", hi) if hi < 1 else math.inf)
        return lo, hi

    def x_step(self, start: float) -> float:
        """Finite-difference step on the transformed scale at the input value ``start``:
        ``step`` when given, else ``0.1 max(1, |x|)`` with ``x`` the transformed start (scipy's
        relative step, as the prototype's fit used it)."""
        if self.step is not None:
            return float(self.step)
        return 0.1 * max(1.0, abs(self.x(start)))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bounds"] = list(self.bounds)
        return {k: v for k, v in d.items() if v not in (None, "")}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Input":
        d = dict(d)
        if "bounds" in d:
            d["bounds"] = tuple(float(b) for b in d["bounds"])
        return cls(**d)


def inputs_from(spec: Sequence) -> list[Input]:
    """Inputs from a list of `Input` or dicts."""
    out = [x if isinstance(x, Input) else Input.from_dict(x) for x in spec]
    names = [i.name for i in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"inputs named twice: {dup}")
    return out


def default_inputs(size: str = "target") -> list[Input]:
    """The prototype's 13 fitted inputs on the default parametrization: mating propensity
    (never-mated peak rate and its age, the again-mating rate, the spread of the persistent
    individual term), separation (peak and long-run rate), the boost of newly formed pairs'
    fertility, the parity factors, the fertility level, the male age shift and the spread of
    fecundity. Under soft or exact size regulation (``size`` ``"target"`` or ``"exact"``) the
    fertility level is solved each generation and has no effect, so it is left out (12 inputs).
    The bounds are the prototype's."""
    out = [
        Input("propensity_first.peak", "logit", (0.02, 0.6), note="peak yearly mating rate of the never mated"),
        Input("propensity_first.mode", "log", (19.0, 36.0), note="age of the peak"),
        Input("propensity_again.level", "logit", (0.01, 0.6), note="yearly mating rate of the mated before"),
        Input("propensity_sd", "log", (0.05, 2.0), note="SD of the persistent individual propensity"),
        Input("separation.peak", "logit", (0.002, 0.4), note="extra separation rate at its peak (pair age 4)"),
        Input("separation.long_run", "logit", (0.0005, 0.1), note="long-run yearly separation rate"),
        Input("fertility_by_pair_age.boost", "log", (0.05, 5.0), note="fertility boost of newly formed pairs"),
        Input("fertility_by_parity.h1", "log", (0.2, 4.0), note="fertility factor after one offspring"),
        Input("fertility_by_parity.h2", "log", (0.05, 2.0), note="after two"),
        Input("fertility_by_parity.h3", "log", (0.05, 2.0), note="after three (then x0.8 each)"),
        Input("fertility_level", "log", (0.05, 0.95), note="nu (only under size='free')"),
        Input("male_age_shift", "log", (0.5, 6.0), note="males follow a female's tables this many years younger; the age kernel's male offset"),
        Input("fecundity_sd", "log", (0.05, 1.5), note="SD of log fecundity"),
    ]
    if size in ("target", "exact"):
        out = [i for i in out if i.name != "fertility_level"]
    elif size != "free":
        raise ValueError(f"size is target, exact or free; got {size!r}")
    return out


def to_x(inputs: Sequence[Input], values: Mapping[str, float]) -> np.ndarray:
    return np.array([i.x(values[i.name]) for i in inputs], dtype=np.float64)


def from_x(inputs: Sequence[Input], x) -> dict[str, float]:
    return {i.name: i.value(v) for i, v in zip(inputs, np.asarray(x, dtype=np.float64))}
