"""Profile references (``kind:name@version``), kinds, statuses and the profile errors.

A reference names one version of one profile. Its written form always carries the kind (D-0125),
because the kinds have separate name spaces: ``ascertainment:ukb_like@3`` and
``simulation:ukb_like@3`` are different profiles. Without ``@version`` a reference means the
registry's default version of that name (`Registry.default`).

Where the kind is implied (the argument of `profiles.population`, the ``population:`` field of a
simulation profile), a reference may be read without it, but it is always written with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..core.errors import SpecError

__all__ = ["KINDS", "STATUSES", "ProfileError", "IncompatibleError", "Ref"]

#: The kinds of reference, each its own name space. ``targets`` are the named target sets.
KINDS = ("population", "ascertainment", "simulation", "targets")

#: The life of a version: ``draft`` may change in place; ``released`` is frozen (values, data and
#: code behavior; any change is a new version); ``retired`` is kept and buildable but not listed
#: by default. Only a released version can be a registry default.
STATUSES = ("draft", "released", "retired")

_NAME = r"[a-z][a-z0-9_]*"
_RX = re.compile(rf"^(?:(?P<kind>{_NAME}):)?(?P<name>{_NAME})(?:@(?P<version>[0-9]+))?$")


class ProfileError(SpecError):
    """A profile, a reference to one, or the registry is invalid, or a profile was misused."""


class IncompatibleError(ProfileError):
    """An ascertainment profile needs something the population does not provide (a hard
    mismatch); ``report`` is the `Compatibility` report."""

    def __init__(self, message: str, report=None):
        super().__init__(message)
        self.report = report


@dataclass(frozen=True, order=True)
class Ref:
    """A reference to a profile: ``kind``, ``name`` and ``version`` (None: the default version).

    ``str(ref)`` is the kind-qualified form, ``"simulation:ukb_like@3"``.
    """

    kind: str
    name: str
    version: int | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ProfileError(f"unknown profile kind {self.kind!r}; expected one of "
                               f"{', '.join(KINDS)}")
        if not re.fullmatch(_NAME, self.name):
            raise ProfileError(f"profile name {self.name!r} must be lowercase letters, digits and "
                               "underscores, starting with a letter")
        if self.version is not None and (isinstance(self.version, bool)
                                         or not isinstance(self.version, int)
                                         or self.version < 1):
            raise ProfileError(f"profile version must be an integer >= 1, got {self.version!r}")

    @classmethod
    def parse(cls, text: "str | Ref", kind: str | None = None) -> "Ref":
        """Read ``"kind:name@version"``, ``"kind:name"``, or, when ``kind`` is given,
        ``"name@version"`` and ``"name"``. A written kind that differs from ``kind`` is refused."""
        if isinstance(text, Ref):
            ref = text
        else:
            if not isinstance(text, str):
                raise ProfileError(f"a profile reference is a string 'kind:name@version', got "
                                   f"{type(text).__name__} {text!r}")
            m = _RX.match(text.strip())
            if m is None:
                raise ProfileError(f"cannot read profile reference {text!r}; write "
                                   "'kind:name@version' (e.g. 'simulation:ukb_like@3')")
            written = m["kind"]
            if written is None and kind is None:
                raise ProfileError(f"profile reference {text!r} names no kind; write "
                                   f"'<kind>:{text}' with kind one of {', '.join(KINDS)}")
            ref = cls(written or kind, m["name"],
                      None if m["version"] is None else int(m["version"]))
        if kind is not None and ref.kind != kind:
            raise ProfileError(f"{str(ref)!r} is a {ref.kind} reference where a {kind} one is "
                               "needed")
        return ref

    @property
    def pinned(self) -> bool:
        """True when the reference names a version."""
        return self.version is not None

    def at(self, version: int) -> "Ref":
        """The same profile at ``version``."""
        return Ref(self.kind, self.name, version)

    def __str__(self) -> str:
        v = "" if self.version is None else f"@{self.version}"
        return f"{self.kind}:{self.name}{v}"

    def __repr__(self) -> str:
        return f"Ref({str(self)!r})"
