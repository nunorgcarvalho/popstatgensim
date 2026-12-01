"""A small JSON Schema validator for the subset the repository's schema files use (``jsonschema`` is
not installed in the shared environment): ``$ref`` to ``#/$defs/...``, ``type``, ``const``, ``enum``,
``required``, ``properties``, ``additionalProperties``, ``items``, ``pattern``, ``minimum``,
``allOf``, ``anyOf``, ``not`` and ``if``/``then``. ``validate`` returns a list of ``path: problem``
strings, empty when the instance is valid."""

from __future__ import annotations

import re
from typing import Any

_TYPES = {
    "object": lambda x: isinstance(x, dict),
    "array": lambda x: isinstance(x, list),
    "string": lambda x: isinstance(x, str),
    "boolean": lambda x: isinstance(x, bool),
    "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
    "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
    "null": lambda x: x is None,
}


def _resolve(root: dict, ref: str) -> dict:
    assert ref.startswith("#/"), ref
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _check(root: dict, schema: Any, x: Any, path: str, out: list[str]) -> None:
    if schema is True or schema == {}:
        return
    if schema is False:
        out.append(f"{path}: not allowed")
        return
    if "$ref" in schema:
        _check(root, _resolve(root, schema["$ref"]), x, path, out)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[t](x) for t in types):
            out.append(f"{path}: expected {types}, got {type(x).__name__}")
            return
    if "const" in schema and x != schema["const"]:
        out.append(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and x not in schema["enum"]:
        out.append(f"{path}: {x!r} is not one of {schema['enum']}")
    if "pattern" in schema and isinstance(x, str) and not re.search(schema["pattern"], x):
        out.append(f"{path}: {x!r} does not match {schema['pattern']!r}")
    if "minimum" in schema and _TYPES["number"](x) and x < schema["minimum"]:
        out.append(f"{path}: {x} is below {schema['minimum']}")
    if isinstance(x, dict):
        for k in schema.get("required", []):
            if k not in x:
                out.append(f"{path}: missing {k!r}")
        props = schema.get("properties", {})
        for k, v in x.items():
            if k in props:
                _check(root, props[k], v, f"{path}/{k}", out)
            elif "additionalProperties" in schema:
                _check(root, schema["additionalProperties"], v, f"{path}/{k}", out)
    if isinstance(x, list) and "items" in schema:
        for i, v in enumerate(x):
            _check(root, schema["items"], v, f"{path}/{i}", out)
    for sub in schema.get("allOf", []):
        _check(root, sub, x, path, out)
    if "anyOf" in schema:
        if not any(not _errors(root, s, x, path) for s in schema["anyOf"]):
            out.append(f"{path}: matches none of anyOf")
    if "not" in schema and not _errors(root, schema["not"], x, path):
        out.append(f"{path}: matches a forbidden schema")
    if "if" in schema and not _errors(root, schema["if"], x, path) and "then" in schema:
        _check(root, schema["then"], x, path, out)


def _errors(root: dict, schema: Any, x: Any, path: str) -> list[str]:
    out: list[str] = []
    _check(root, schema, x, path, out)
    return out


def validate(instance: Any, schema: dict) -> list[str]:
    return _errors(schema, schema, instance, "")
