"""Frozen, validated, JSON round-trippable configuration objects ("specs").

A subclass of :class:`Spec` is a frozen, keyword-only dataclass. A polymorphic family is an
abstract base plus classes tagged with a ``kind`` (unique within the family)::

    class Component(Spec, abstract=True): ...
    class Additive(Component, kind="additive"):
        var: float
        n_causal: int | None = None
        def validate(self):                       # every validate() in the hierarchy runs
            if self.var < 0:
                raise ValueError(f"var must be >= 0, got {self.var}")

    Component.from_dict({"kind": "additive", "var": 0.5})   # -> Additive(var=0.5)

Fields are coerced to their annotation: float, int, bool, str, ``X | None``, ``Literal``,
``tuple[X, ...]``, ``dict[str, X]``, ``np.ndarray`` / ``NDArray[dtype]`` (kept read-only), and
nested specs, which may be given as dicts.
"""

import dataclasses
import difflib
import json
import sys
import types
import typing
from collections.abc import Mapping
from dataclasses import MISSING, field  # noqa: F401  (field is re-exported for default_factory)
from typing import Any, ClassVar, Literal, Union, get_args, get_origin

import numpy as np

from .errors import SpecError

__all__ = ["Spec", "field"]
if sys.version_info >= (3, 11):
    from typing import dataclass_transform as _transform  # a form type checkers can follow
else:  # Python 3.10: no dataclass_transform; the runtime stub is a no-op
    def _transform(**_):
        return lambda c: c


def _err(loc: str, detail: str) -> SpecError:
    e = SpecError(f"{loc}: {detail}")
    e.loc, e.detail = loc, detail
    return e


def _show(v) -> str:
    s = repr(v)
    return f"{type(v).__name__} {s if len(s) <= 40 else s[:37] + '...'}"


def _check(key, options, loc, what, owner=""):
    if key not in options:
        close = difflib.get_close_matches(str(key), [str(o) for o in options], n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise _err(loc, f"unknown {what} {key!r}{owner}; expected one of "
                        f"{', '.join(map(repr, options))}{hint}")


def _array(v, tp, loc):
    args = get_args(tp)  # NDArray[np.float64] is ndarray[shape, dtype[np.float64]]
    dt = get_args(args[1])[0] if len(args) == 2 and get_args(args[1]) else None
    dt = np.dtype(dt) if dt in np.sctypeDict.values() else None
    if isinstance(v, np.ndarray) and not v.flags.writeable and dt in (None, v.dtype):
        return v
    try:
        a = np.array(v)
    except ValueError:  # ragged nested lists
        a = None
    if a is None or a.dtype.kind not in "biuf":
        raise _err(loc, f"expected a rectangular numeric array, got {_show(v)}")
    if dt is not None and a.dtype != dt:
        if not np.can_cast(a.dtype, dt, "same_kind"):
            raise _err(loc, f"expected an array of {dt}, got {a.dtype} values")
        a = a.astype(dt)
    a.flags.writeable = False
    return a


def _coerce(v, tp, loc):
    """Check ``v`` against annotation ``tp``; return it in canonical (immutable) form."""
    if tp is Any or tp is object:
        return v
    origin, args = get_origin(tp), get_args(tp)
    if origin in (Union, types.UnionType):
        if v is None and type(None) in args:
            return None
        opts = [a for a in args if a is not type(None)]
        for a in opts:
            try:
                return _coerce(v, a, loc)
            except SpecError:
                if len(opts) == 1:
                    raise
        raise _err(loc, f"expected {str(tp).replace('typing.', '')}, got {_show(v)}")
    if origin is Literal:
        if any(v == a and type(v) is type(a) for a in args):
            return v
        _check(v, args, loc, "value")
    if tp is np.ndarray or origin is np.ndarray:
        return _array(v, tp, loc)
    if isinstance(tp, type) and issubclass(tp, Spec) and isinstance(v, Mapping):
        return tp.from_dict(v, _loc=loc)
    if tp is tuple or origin is tuple:
        v = v.tolist() if isinstance(v, np.ndarray) else v
        if not isinstance(v, (list, tuple)):
            raise _err(loc, f"expected a list or tuple, got {_show(v)}")
        each = [args[0] if args else Any] * len(v) if len(args) != 2 or args[1] is ... else args
        if len(each) != len(v):
            raise _err(loc, f"expected {len(each)} items, got {len(v)}")
        return tuple(_coerce(x, t, f"{loc}[{i}]") for i, (x, t) in enumerate(zip(v, each)))
    if tp is dict or origin in (dict, Mapping):
        if not isinstance(v, Mapping) or not all(isinstance(k, str) for k in v):
            raise _err(loc, f"expected a dict with str keys, got {_show(v)}")
        return {k: _coerce(x, args[1] if args else Any, f"{loc}[{k!r}]") for k, x in v.items()}
    number = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
    if tp is float and number:
        return float(v)
    if tp is int and number and float(v).is_integer():  # 1e5 in a manifest is fine
        return int(v)
    if tp is bool and isinstance(v, (bool, np.bool_)):
        return bool(v)
    if tp in (float, int, bool) or (isinstance(tp, type) and not isinstance(v, tp)):
        raise _err(loc, f"expected {getattr(tp, '__name__', tp)}, got {_show(v)}")
    return v  # an instance of tp, Any, or a typing construct that is not checked


_NUMBER = (int, float, np.integer, np.floating)


def _coercer(tp):
    """A ``(v, loc) -> canonical v`` function for annotation ``tp``, built once per field.

    Common scalar annotations get a fast path for an already-canonical value; every other value
    (and every error) goes through :func:`_coerce`, so the result is the same either way.
    """
    if tp is Any or tp is object:
        return lambda v, loc: v
    if tp is float:
        return lambda v, loc: (float(v) if isinstance(v, _NUMBER) and not isinstance(v, bool)
                               else _coerce(v, tp, loc))
    if tp is int:
        return lambda v, loc: (v if type(v) is int else _coerce(v, tp, loc))
    if tp is bool:
        return lambda v, loc: (v if type(v) is bool else _coerce(v, tp, loc))
    if tp is str:
        return lambda v, loc: (v if type(v) is str else _coerce(v, tp, loc))
    return lambda v, loc: _coerce(v, tp, loc)


def _plan(cls):
    """Per-class ``(((name, coercer), ...), (validate, ...))``, built once and cached on ``cls``."""
    plan = cls.__dict__.get("_plan_cache")
    if plan is None:
        hints = typing.get_type_hints(cls)
        plan = (tuple((f.name, _coercer(hints[f.name])) for f in dataclasses.fields(cls)),
                tuple(k.__dict__["validate"] for k in reversed(cls.__mro__)
                      if "validate" in k.__dict__))
        cls._plan_cache = plan
    return plan


def _to_json(v, loc):
    if isinstance(v, Spec):
        return v._dump(loc)
    if isinstance(v, (np.ndarray, np.generic)):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_to_json(x, f"{loc}[{i}]") for i, x in enumerate(v)]
    if isinstance(v, Mapping):
        return {k: _to_json(x, f"{loc}[{k!r}]") for k, x in v.items()}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    raise _err(loc, f"{_show(v)} cannot be written to JSON")


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b or (a != a and b != b)  # NaN equals NaN inside specs


@_transform(kw_only_default=True, frozen_default=True)
class Spec:
    """Base class of user-facing configuration objects; see the module docstring."""

    kind: ClassVar[str | None] = None

    def __init_subclass__(cls, *, kind: str | None = None, abstract: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        name = cls.__qualname__
        if "__post_init__" in cls.__dict__:
            raise TypeError(f"{name}: define validate(self) instead of __post_init__")
        cls.kind, cls._abstract, cls._registry, cls._plan_cache = kind, abstract, {}, None
        dataclasses.dataclass(cls, frozen=True, kw_only=True, eq=False, repr=False)
        if "kind" in cls.__dataclass_fields__ or (abstract and kind is not None):
            raise TypeError(f"{name}: 'kind' is set in the class statement, and not on abstracts")
        for base in cls.__mro__ if kind is not None else ():
            if base is Spec or not issubclass(base, Spec):
                continue
            other = base._registry.get(kind, cls)  # re-running a definition replaces it
            if (other.__module__, other.__qualname__) != (cls.__module__, name):
                raise TypeError(f"kind {kind!r} of {name} is already used by "
                                f"{other.__module__}.{other.__qualname__} under {base.__name__}")
            base._registry[kind] = cls

    def __post_init__(self):
        cls = type(self)
        if cls._abstract:
            raise _err(cls.__name__, f"is abstract; use one of its kinds {sorted(cls._registry)}")
        prefix = cls.__name__ + "."
        coercers, validators = _plan(cls)
        for name, coerce in coercers:
            object.__setattr__(self, name, coerce(getattr(self, name), prefix + name))
        for validate in validators:
            try:
                validate(self)
            except (ValueError, TypeError) as e:
                raise _err(cls.__name__, getattr(e, "detail", str(e))) from e

    @classmethod
    def from_dict(cls, data: Mapping, *, _loc: str | None = None) -> "Spec":
        """Build a spec from plain data; ``data["kind"]`` selects the subclass within ``cls``."""
        loc = _loc or cls.__name__
        if not isinstance(data, Mapping):
            raise _err(loc, f"expected {cls.__name__} or a dict for it, got {_show(data)}")
        data = dict(data)
        kind = data.pop("kind", None)
        if kind is None and cls._abstract:
            raise _err(loc, f"missing 'kind' for {cls.__name__}; one of {sorted(cls._registry)}")
        if kind is not None:
            _check(kind, sorted(cls._registry), loc, "kind", f" for {cls.__name__}")
        target = cls if kind is None else cls._registry[kind]
        fields = [f for f in dataclasses.fields(target) if f.init]
        for key in data:
            _check(key, [f.name for f in fields], loc, "key", f" for {target.__name__}")
        for f in fields:
            if f.name not in data and f.default is MISSING and f.default_factory is MISSING:
                raise _err(loc, f"missing required field {f.name!r} of {target.__name__}")
        try:
            return target(**data)
        except SpecError as e:
            if _loc is None or not getattr(e, "loc", "").startswith(target.__name__):
                raise
            raise _err(_loc + e.loc[len(target.__name__):], e.detail) from None

    def to_dict(self) -> dict:
        """Plain-JSON form: ``kind`` first (if any), then every field; arrays become lists."""
        return self._dump(type(self).__name__)

    def _dump(self, loc: str) -> dict:
        out = {} if self.kind is None else {"kind": self.kind}
        for f in dataclasses.fields(self):
            out[f.name] = _to_json(getattr(self, f.name), f"{loc}.{f.name}")
        return out

    def replace(self, **changes) -> "Spec":
        """Copy with some fields changed; the copy is coerced and validated again."""
        for key in changes:
            _check(key, [f.name for f in dataclasses.fields(self)], type(self).__name__, "field")
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        parts = []
        for f in dataclasses.fields(self):  # only fields that differ from their default
            v = getattr(self, f.name)
            d = f.default_factory() if f.default_factory is not MISSING else f.default
            if d is MISSING or not _same(v, d):
                big = isinstance(v, np.ndarray) and v.size > 6
                parts.append(f"{f.name}=" + (f"<array {v.dtype} {v.shape}>" if big else repr(v)))
        return f"{type(self).__name__}({', '.join(parts)})"

    def __eq__(self, other):
        if not isinstance(other, Spec):
            return NotImplemented
        return type(self) is type(other) and all(
            _same(getattr(self, f.name), getattr(other, f.name)) for f in dataclasses.fields(self))

    def __hash__(self):
        return hash((type(self), json.dumps(self.to_dict(), sort_keys=True)))
