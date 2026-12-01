"""Record types: Estimate, Measurement, CheckResult and the Verdict vocabulary.

Integration design sections 3.5 and 4.6 (the result record as the engine writes it: see
`CheckResult`). Every record has a plain-JSON form (`to_dict`,
`from_dict`, `to_json`, `from_json`) that round trips exactly. Standard library and numpy only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Mapping

import numpy as np

MEASUREMENT_SCHEMA = "psgs.measurement/1"
CHECK_RESULT_SCHEMA = "psgs.check_result/1"
MEASUREMENT_ERROR_SCHEMA = "psgs.measurement_error/1"


class Verdict(str, Enum):
    """Outcome of a check (section 4.6)."""

    HOLDS = "holds"
    VIOLATED = "violated"
    INCONCLUSIVE = "inconclusive"
    BY_CONSTRUCTION = "by_construction"
    NOT_APPLICABLE = "not_applicable"
    NOT_RUN = "not_run"
    ERROR = "error"


class Method(str, Enum):
    """How a result was obtained (section 4.6; the claim methods of 4.5 plus `spec`)."""

    SPEC = "spec"
    SIMULATION = "simulation"
    PEDIGREE = "pedigree"
    SELF = "self"
    SYMBOLIC = "symbolic"


class Diagnosis(str, Enum):
    """What a claim's outcome says about the assumptions it rests on (section 4.5)."""

    CONFIRMED = "confirmed"
    HOLDS_DESPITE = "holds_despite"
    EXPLAINED = "explained"
    DISCREPANCY = "discrepancy"


class CheckKind(str, Enum):
    STRUCTURAL = "structural"
    DERIVED = "derived"
    SENSITIVITY = "sensitivity"


class SubjectType(str, Enum):
    CLAIM = "claim"
    ASSUMPTION = "assumption"


def jsonable(x: Any) -> Any:
    """Convert numpy scalars and arrays, tuples and enums to plain JSON types, recursively.

    Non-finite floats become strings ("nan", "inf", "-inf") because strict JSON has no
    literal for them; `float()` reads them back.
    """
    if isinstance(x, Enum):
        return x.value
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if hasattr(x, "to_dict"):
        return x.to_dict()
    raise TypeError(f"not JSON serializable: {type(x).__name__}")


def check_keys(cls: type, d: Mapping[str, Any], extra: tuple[str, ...] = ()) -> None:
    """Raise if `d` has a key that `cls` does not define (a typo must not pass silently)."""
    allowed = {f.name for f in fields(cls)} | set(extra)
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown field(s) {sorted(unknown)}")


def _enum(cls: type[Enum], value: Any, what: str) -> Enum:
    try:
        return cls(value)
    except ValueError:
        raise ValueError(f"{what}: {value!r} is not one of {[e.value for e in cls]}") from None


@dataclass
class Estimate:
    """A statistic with its sampling uncertainty (section 3.4). Scalars or per-label lists."""

    value: Any
    se: Any = None
    se_method: str | None = None
    n_units: Any = None
    n_groups: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: jsonable(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Estimate":
        check_keys(cls, d)
        return cls(**d)


@dataclass
class Measurement:
    """One quantity request evaluated on one cohort (section 3.5).

    `quantity` is the request in its JSON form; `value` and `se` are scalars, or lists indexed by
    `index["labels"]`. Large values go to a sidecar file named in `sidecar`.
    """

    id: str
    quantity: dict[str, Any]
    value: Any
    on: dict[str, Any] = field(default_factory=dict)
    index: Any = None      # {"name": ..., "labels": [...]} for an indexed value, None for a scalar
    se: Any = None
    se_method: str | None = None
    n_units: Any = None
    n_groups: Any = None
    sidecar: dict[str, str] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    schema: str = MEASUREMENT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != MEASUREMENT_SCHEMA:
            raise ValueError(f"unsupported measurement schema {self.schema!r}")

    @property
    def estimate(self) -> Estimate:
        return Estimate(self.value, self.se, self.se_method, self.n_units, self.n_groups)

    def to_dict(self) -> dict[str, Any]:
        d = {"schema": self.schema}
        d.update({f.name: jsonable(getattr(self, f.name)) for f in fields(self) if f.name != "schema"})
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Measurement":
        check_keys(cls, d)
        return cls(**d)


@dataclass
class MeasurementError:
    """A requested measurement an executor could not serve. In a file it is one JSON line next to
    the records (``psgs.measurement_error/1``): the study (its digest), the request ``id`` and
    the message. Plain text only: it never carries a value."""

    study: str
    id: str | None
    error: str
    schema: str = MEASUREMENT_ERROR_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != MEASUREMENT_ERROR_SCHEMA:
            raise ValueError(f"unsupported measurement error schema {self.schema!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "study": self.study, "id": self.id, "error": self.error}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MeasurementError":
        check_keys(cls, d)
        return cls(**d)


@dataclass
class CheckResult:
    """The result record of a check (section 4.6). pathMgr writes the same record.

    ``relation`` is the relation that was judged (``=``, ``≈``, ``!=``, ``<``, ``>``) and ``min``
    the margin of a sign or inequality claim (design 4.6). ``tolerance`` is the rule applied
    (``{"abs": a}``, ``{"rel": r}`` or ``{"rel": r, "of": expr}``; none for ``<`` and ``>``, which
    use no band, and for ``!=`` the band inside which the difference is credibly negligible);
    ``band`` is the half-width it came to, a number or a list over the labels of ``table``, and
    null for a sign or inequality result, so that "0.49 against 0" under ``!=`` is not read as a
    failed equality.
    ``because`` lists the reasons behind a structural verdict (``{"path", "reason"}``);
    ``error_scale`` is the expected error an approximation states for itself, measured;
    ``confidence_z`` is the confidence the plan states; the interval is ``deviation ± quantile * se``
    with ``quantile`` the Student quantile at that confidence on ``df`` degrees of freedom
    (``replicates - 1``; None with one replicate, where ``quantile`` is ``confidence_z`` and the
    flag ``single_replicate`` is set). ``se_within`` is the within-run standard error beside a
    replicate spread, a diagnostic that never replaces ``se``;
    ``reverse_slope`` and ``slope_product`` are set for a ``regression`` claim whose two sides are
    realized statistics with independent noise: the slope of the reverse regression and the product
    of the two slopes (the mean over replicates); the flag ``attenuation_risk`` marks two slopes
    and a product below 1, and then a ``violated`` verdict is reported ``inconclusive`` (4.3);
    ``replicates_needed`` is the replicates that would resolve an inconclusive result (the largest
    over the rows, which keep their own). A sensitivity result carries ``sweep``::

        {"parameter": {path: [values]}, "driver": expr | None, "own": value,
         "targets": [{"id", "own_verdict", "trips_between": [a, b] | None, "trips_at",
                      "trips_at_driver", "margin",
                      "curve": [{"value", "driver", "deviation", "se", "verdict"}]}]}

    and ``figure`` holds only what a drawing needs (the kind and its data).
    """

    subject: dict[str, str]                     # {"type": "claim" | "assumption", "id": ...}
    check: CheckKind
    method: Method
    verdict: Verdict
    scenario: str | None = None
    profile: str | None = None
    relation: str | None = None                 # the relation judged: =, ≈, !=, <, > (derived checks)
    min: float | None = None                    # the margin of a sign or inequality claim
    flags: list[str] = field(default_factory=list)
    diagnosis: Diagnosis | None = None
    lhs: Any = None
    rhs: Any = None
    deviation: Any = None
    se: Any = None
    z: Any = None
    tolerance: dict[str, Any] | None = None
    band: Any = None
    confidence_z: float | None = None
    quantile: float | None = None               # the Student multiplier q of the interval d ± q s
    df: int | None = None                       # its degrees of freedom (None: normal, q = z)
    se_within: Any = None                       # within-run SE, a diagnostic beside the spread
    reverse_slope: float | None = None          # regression with noise on both sides: slope of the reverse fit
    slope_product: float | None = None          # and the product of the two slopes (flag attenuation_risk)
    replicates: int | None = None
    replicates_needed: int | None = None
    error_scale: float | None = None
    because: list[Any] = field(default_factory=list)
    sweep: dict[str, Any] | None = None
    in_force: list[Any] = field(default_factory=list)   # claims: {id, status, except_pairs, applies}
    rests_on: dict[str, str] = field(default_factory=dict)   # assumption id -> its verdict string
    table: list[Any] = field(default_factory=list)
    figure: dict[str, Any] | None = None
    messages: list[str] = field(default_factory=list)
    reason: str | None = None                   # required with `not_applicable`
    provenance: dict[str, Any] = field(default_factory=dict)
    schema: str = CHECK_RESULT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != CHECK_RESULT_SCHEMA:
            raise ValueError(f"unsupported check result schema {self.schema!r}")
        self.check = _enum(CheckKind, self.check, "check")
        self.method = _enum(Method, self.method, "method")
        self.verdict = _enum(Verdict, self.verdict, "verdict")
        if self.diagnosis is not None:
            self.diagnosis = _enum(Diagnosis, self.diagnosis, "diagnosis")
        st = self.subject.get("type")
        if st not in {e.value for e in SubjectType} or not self.subject.get("id"):
            raise ValueError(f"subject must be {{'type': claim|assumption, 'id': ...}}, got {self.subject!r}")
        if self.verdict is Verdict.NOT_APPLICABLE and not self.reason:
            raise ValueError("a not_applicable result needs a reason")

    def to_dict(self) -> dict[str, Any]:
        d = {"schema": self.schema}
        d.update({f.name: jsonable(getattr(self, f.name)) for f in fields(self) if f.name != "schema"})
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CheckResult":
        check_keys(cls, d)
        return cls(**d)


def to_json(record: Any, **kwargs: Any) -> str:
    """Serialize any record (or list of records) to a JSON string."""
    return json.dumps(jsonable(record), allow_nan=False, **kwargs)


def from_json(text: str) -> Measurement | CheckResult | MeasurementError:
    """Read one record, choosing the type from its `schema` field."""
    d = json.loads(text)
    schema = d.get("schema")
    if schema == MEASUREMENT_SCHEMA:
        return Measurement.from_dict(d)
    if schema == CHECK_RESULT_SCHEMA:
        return CheckResult.from_dict(d)
    if schema == MEASUREMENT_ERROR_SCHEMA:
        return MeasurementError.from_dict(d)
    raise ValueError(f"unknown record schema {schema!r}")
