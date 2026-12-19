"""Parametrizations of `YearlyMating`: a few named numbers per input curve.

A `YearlyMating` takes whole tables (mating propensity by age, separation by pair age, ...).
A fit varies a few numbers instead: the **shape** of a table (a registered function of a few
coefficients) and the coefficients. A `Parametrization` says, for each `YearlyMating` field, a
literal value or a shape with its coefficients; every number in it has a dotted **input name**
(``propensity_sd``, ``propensity_first.peak``, ``founder_birth_year.sd``), which is what a fitted
input (`inputs.Input`) names. A coefficient written ``"@field"`` takes the value of another
field (the age kernel's ``male_offset: "@male_age_shift"``), so one input can drive two places.

::

    P = Parametrization.default()                 # the prototype's curves (demog.py)
    P.values()                                    # {input name: value} of every number
    model = P.build({"propensity_first.peak": 0.2, "separation.long_run": 0.01})

Shapes (`SHAPES`; register more with `shape`):

==================  ======================================================================
``rate_lognormal``  yearly mating rate ``peak * exp(-log(x)^2 / (2 width^2))``,
                    ``x = max(age - first + 0.5, 0.5) / (mode - first)``, as propensities
                    (`eta_from_rate`); the never-mated propensity of the prototype
``rate_plateau``    rate ``level`` from age ``start``, decaying as ``exp(-(age - decline) /
                    decline_scale)`` after age ``decline``, at least ``floor``, as propensities
``hump``            ``peak (d / at) exp(1 - d / at) + long_run`` over pair ages ``d = 0 ..
                    length - 1`` (separation: a peak at ``at`` years, then ``long_run``)
``early_boost``     ``1 + boost exp(-d / scale)``, ``d = 0 .. length - 1`` (fertility by pair
                    age: newly formed pairs more likely to have offspring)
``parity``          ``(1, h1, h2, h3, h3 decay, h3 decay^2, ...)``, ``length`` entries
                    (fertility by earlier offspring of both mates; the free table)
``parity_drop``     ``h_k = c + (1 - c) / (1 + exp(s (k - 1.5)))``, ``c = floor``, ``s =
                    sharpness``, divided by ``h_0`` so the table starts at 1; ``k = 0 .. length - 1``
                    (a fall around two offspring to the level ``floor`` of large families)
``parity_rise_fall`` ``h_k = (k + 1)^rise exp(-fall k)``, ``k = 0 .. length - 1`` (``h_0 = 1``; a
                    rise at the rate ``rise``, then a fall at the rate ``fall``)
``logistic_decline`` ``1 / (1 + exp((age - midpoint) / scale))``, ``early`` below age
                    ``early_below`` (fertility by the mother's age)
``age_kernel``      `Affinity.kernel` on ``"age"`` of width ``width``, males ``male_offset``
                    years older the closest match
``age_location_kernel`` ``age_kernel`` plus, when ``location_width > 0``, a Gaussian kernel of
                    that width (km) on the mating deme's coordinates (``"x"``, ``"y"``)
``mean_sd``         the pair ``(mean, sd)`` (``founder_birth_year``)
``twin_rates``      `Twins` with shares ``mz`` and ``dz`` of births (None when both are 0)
==================  ======================================================================
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Mapping

import numpy as np

from ...mating.yearly import Affinity, YearlyMating, eta_from_rate

__all__ = ["SHAPES", "shape", "Parametrization", "DEFAULT_PARAMETERS"]

#: Registered shapes: name -> (function(coefficients, age_window) -> value, default coefficients).
SHAPES: dict[str, tuple[Callable, dict]] = {}


def shape(name: str, **defaults):
    """Decorator: register ``f(c, age_window)`` (``c`` the coefficients, defaults filled) as the
    shape ``name``. Re-registering replaces it."""
    def deco(f):
        SHAPES[name] = (f, dict(defaults))
        return f
    return deco


def _ages(age_window) -> np.ndarray:
    return np.arange(int(age_window[0]), int(age_window[1]) + 1, dtype=np.float64)


def _tuple(v) -> tuple:
    return tuple(round(float(x), 12) for x in np.asarray(v, dtype=np.float64).ravel())


@shape("rate_lognormal", peak=0.14, mode=24.0, width=0.45)
def _rate_lognormal(c, age_window):
    a = _ages(age_window)
    first = float(age_window[0])
    if not c["mode"] > first:
        raise ValueError(f"rate_lognormal: mode ({c['mode']}) must be above the first fertile "
                         f"age ({first})")
    x = np.maximum(a - first + 0.5, 0.5) / (c["mode"] - first)
    m = c["peak"] * np.exp(-np.log(x) ** 2 / (2 * c["width"] ** 2))
    return _tuple(eta_from_rate(np.clip(m, 1e-9, 1 - 1e-9)))


@shape("rate_plateau", level=0.10, start=18.0, decline=40.0, decline_scale=4.0, floor=1e-6)
def _rate_plateau(c, age_window):
    a = _ages(age_window)
    m = c["level"] * np.where(a < c["decline"], 1.0, np.exp(-(a - c["decline"]) / c["decline_scale"]))
    m = np.maximum(m * (a >= c["start"]), c["floor"])
    return _tuple(eta_from_rate(np.clip(m, 1e-9, 1 - 1e-9)))


@shape("hump", peak=0.035, long_run=0.012, at=4.0, length=40)
def _hump(c, age_window):
    d = np.arange(int(c["length"]), dtype=np.float64)
    return _tuple(np.clip(c["peak"] * (d / c["at"]) * np.exp(1 - d / c["at"]) + c["long_run"], 0.0, 1.0))


@shape("early_boost", boost=0.8, scale=2.0, length=40)
def _early_boost(c, age_window):
    d = np.arange(int(c["length"]), dtype=np.float64)
    return _tuple(1.0 + c["boost"] * np.exp(-d / c["scale"]))


@shape("parity", h1=1.2, h2=0.35, h3=0.25, decay=0.8, length=12)
def _parity(c, age_window):
    n = int(c["length"])
    if n < 4:
        raise ValueError("parity: length must be >= 4")
    return _tuple([1.0, c["h1"], c["h2"]] + [c["h3"] * c["decay"] ** i for i in range(n - 3)])


@shape("parity_drop", floor=0.35, sharpness=3.0, length=12)
def _parity_drop(c, age_window):
    n = int(c["length"])
    if n < 2:
        raise ValueError("parity_drop: length must be >= 2")
    if not (c["floor"] >= 0 and np.isfinite(c["floor"]) and np.isfinite(c["sharpness"])):
        raise ValueError("parity_drop: floor must be a finite number >= 0 and sharpness finite")
    k = np.arange(n, dtype=np.float64)
    h = c["floor"] + (1.0 - c["floor"]) / (1.0 + np.exp(c["sharpness"] * (k - 1.5)))
    if not h[0] > 0:
        raise ValueError("parity_drop: the curve at no offspring must be > 0")
    return _tuple(h / h[0])


@shape("parity_rise_fall", rise=2.0, fall=1.3, length=12)
def _parity_rise_fall(c, age_window):
    n = int(c["length"])
    if n < 2:
        raise ValueError("parity_rise_fall: length must be >= 2")
    if not (np.isfinite(c["rise"]) and np.isfinite(c["fall"])):
        raise ValueError("parity_rise_fall: rise and fall must be finite")
    k = np.arange(n, dtype=np.float64)
    return _tuple(np.exp(c["rise"] * np.log(k + 1.0) - c["fall"] * k))


@shape("logistic_decline", midpoint=40.0, scale=2.5, early=0.3, early_below=17.0)
def _logistic_decline(c, age_window):
    a = _ages(age_window)
    f = 1.0 / (1.0 + np.exp((a - c["midpoint"]) / c["scale"]))
    f[a < c["early_below"]] = c["early"]
    return _tuple(f)


@shape("age_kernel", width=2.5, male_offset=2.5)
def _age_kernel(c, age_window):
    return Affinity.kernel("age", float(c["width"]), male_offset=float(c["male_offset"]))


@shape("age_location_kernel", width=2.5, male_offset=2.5, location_width=0.0)
def _age_location_kernel(c, age_window):
    aff = Affinity.kernel("age", float(c["width"]), male_offset=float(c["male_offset"]))
    if float(c["location_width"]) > 0:
        aff = aff + Affinity.kernel(("x", "y"), float(c["location_width"]))
    return aff


@shape("mean_sd", mean=0.0, sd=6.0)
def _mean_sd(c, age_window):
    return (float(c["mean"]), float(c["sd"]))


@shape("twin_rates", mz=0.0, dz=0.0)
def _twin_rates(c, age_window):
    from ...mating.twins import Twins

    if float(c["mz"]) <= 0 and float(c["dz"]) <= 0:
        return None
    return Twins(mz=float(c["mz"]), dz=float(c["dz"]))


#: The default parametrization: the prototype's demographic curves (thesisMgr
#: notes/teaching/sims/explore/mating_model/demog.py, ``DEFAULT``), with age matching by a
#: Gaussian kernel of 2.5 years (males ``male_age_shift`` years older the closest match), as in
#: ``validation/yearly_mating_scale.py``. Fields not named keep `YearlyMating`'s defaults
#: (``size="target"``, ``birth_years="stationary"``, ``founder_birth_year=(0, 6)``, ...).
DEFAULT_PARAMETERS: dict[str, Any] = {
    "age_window": [16, 50],
    "propensity_first": {"shape": "rate_lognormal", "peak": 0.14, "mode": 24.0, "width": 0.45},
    "propensity_again": {"shape": "rate_plateau", "level": 0.10},
    "propensity_sd": 0.6,
    "male_age_shift": 2.5,
    "separation": {"shape": "hump", "peak": 0.035, "long_run": 0.012},
    "fertility_level": 0.3,
    "fertility_by_age": {"shape": "logistic_decline"},
    "fertility_by_pair_age": {"shape": "early_boost", "boost": 0.8},
    "fertility_by_parity": {"shape": "parity", "h1": 1.2, "h2": 0.35, "h3": 0.25},
    "fertility_year_after_birth": 0.0,
    "fertility_decay_after_birth": 0.0,
    "fecundity_sd": 0.4,
    "affinity": {"shape": "age_kernel", "width": 2.5, "male_offset": "@male_age_shift"},
    "founder_birth_year": {"shape": "mean_sd", "mean": 0.0, "sd": 6.0},
}


def _is_shape(v) -> bool:
    return isinstance(v, Mapping) and "shape" in v


def _number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


class Parametrization:
    """`YearlyMating` fields as literal values or shapes (module notes).

    Parameters
    ----------
    parameters : dict
        Field name -> a literal value (anything `YearlyMating` takes for it) or a shape,
        ``{"shape": name, coefficient: value, ...}`` (missing coefficients take the shape's
        defaults). Fields not named keep `YearlyMating`'s defaults.
    """

    def __init__(self, parameters: Mapping[str, Any]):
        fields = set(YearlyMating.__dataclass_fields__) - {"overrides"}
        bad = set(parameters) - fields
        if bad:
            raise ValueError(f"unknown YearlyMating fields {sorted(bad)}")
        self.parameters = copy.deepcopy(dict(parameters))
        for k, v in self.parameters.items():
            if _is_shape(v):
                if v["shape"] not in SHAPES:
                    raise ValueError(f"{k}: unknown shape {v['shape']!r}; registered: "
                                     f"{', '.join(sorted(SHAPES))}")
                unknown = set(v) - {"shape"} - set(SHAPES[v["shape"]][1])
                if unknown:
                    raise ValueError(f"{k}: shape {v['shape']!r} has no coefficients {sorted(unknown)}")
                self.parameters[k] = {"shape": v["shape"], **SHAPES[v["shape"]][1],
                                      **{c: x for c, x in v.items() if c != "shape"}}

    @classmethod
    def default(cls) -> "Parametrization":
        """`DEFAULT_PARAMETERS` (the prototype's curves)."""
        return cls(DEFAULT_PARAMETERS)

    def to_dict(self) -> dict:
        return copy.deepcopy(self.parameters)

    @classmethod
    def from_dict(cls, d: Mapping) -> "Parametrization":
        return cls(d)

    # -- input names ----------------------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        """``{input name: value}`` of every number: scalar fields by name, shape coefficients as
        ``field.coefficient`` (references ``"@field"`` included as written)."""
        out = {}
        for k, v in self.parameters.items():
            if _is_shape(v):
                for c, x in v.items():
                    if c != "shape":
                        out[f"{k}.{c}"] = x
            elif _number(v):
                out[k] = v
        return out

    def get(self, name: str):
        field, _, coef = name.partition(".")
        if field not in self.parameters:
            if not coef and field in YearlyMating.__dataclass_fields__:
                return YearlyMating.__dataclass_fields__[field].default
            raise KeyError(f"no input {name!r} (field {field!r} is not in the parametrization)")
        v = self.parameters[field]
        if coef:
            if not _is_shape(v) or coef not in v:
                raise KeyError(f"no input {name!r}: {field!r} has no coefficient {coef!r}")
            return v[coef]
        if _is_shape(v):
            raise KeyError(f"{name!r} is a shape; name one of its coefficients "
                           f"({', '.join(c for c in v if c != 'shape')})")
        return v

    def has(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except KeyError:
            return False

    def with_values(self, values: Mapping[str, Any]) -> "Parametrization":
        """A copy with the named inputs set (a scalar field not named before is added)."""
        p = copy.deepcopy(self.parameters)
        for name, x in values.items():
            field, _, coef = name.partition(".")
            if coef:
                if field not in p or not _is_shape(p[field]) or coef not in p[field]:
                    raise KeyError(f"no input {name!r}")
                p[field][coef] = x
            else:
                if field not in YearlyMating.__dataclass_fields__ or field == "overrides":
                    raise KeyError(f"no YearlyMating field {field!r}")
                if field in p and _is_shape(p[field]):
                    raise KeyError(f"{name!r} is a shape; name one of its coefficients")
                p[field] = x
        return Parametrization(p)

    # -- the model ------------------------------------------------------------------------------

    def fields(self, values: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The `YearlyMating` field values (shapes evaluated) with ``values`` set."""
        P = self.with_values(values) if values else self
        lit = {k: v for k, v in P.parameters.items() if not _is_shape(v)}
        window = tuple(lit.get("age_window", YearlyMating.__dataclass_fields__["age_window"].default))

        def resolve(x, where):
            if isinstance(x, str) and x.startswith("@"):
                ref = x[1:]
                if ref in lit:
                    return lit[ref]
                d = YearlyMating.__dataclass_fields__.get(ref)
                if d is None:
                    raise ValueError(f"{where}: reference {x!r} names no field")
                return d.default
            return x

        out = dict(lit)
        for k, v in P.parameters.items():
            if _is_shape(v):
                f, _ = SHAPES[v["shape"]]
                c = {name: resolve(x, f"{k}.{name}") for name, x in v.items() if name != "shape"}
                out[k] = f(c, window)
        for k in ("age_window", "founder_birth_year"):
            if k in out and isinstance(out[k], list):
                out[k] = tuple(out[k])
        return out

    def build(self, values: Mapping[str, Any] | None = None, **fixed) -> YearlyMating:
        """The `YearlyMating` with ``values`` (input name -> value) set; ``fixed`` adds or
        replaces whole fields (``overrides=...``)."""
        return YearlyMating(**{**self.fields(values), **fixed})

    def __repr__(self) -> str:
        return f"Parametrization({sorted(self.parameters)})"
