"""Shared pytest configuration for the popstatgensim beta test suite."""

from importlib.util import find_spec
from pathlib import Path

import pytest

_CHECKS_DIR = Path(__file__).parent / "checks"
# What `popstatgensim[checks]` installs and the engine's tests need (threadpoolctl is optional;
# PyYAML, which reads the translation files, is a dependency of the simulator itself)
_CHECKS_EXTRA = ("sympy",)


def pytest_collection_modifyitems(config, items):
    """Mark every test under ``tests/checks/`` ``checks`` (the verification engine; tests elsewhere
    that exercise it carry the marker themselves), and skip the marked tests when the extra
    ``popstatgensim[checks]`` is not installed, so the simulator's tests run cleanly without it."""
    missing = [m for m in _CHECKS_EXTRA if find_spec(m) is None]
    skip = pytest.mark.skip(reason=f"needs popstatgensim[checks] (missing: {', '.join(missing)})")
    for item in items:
        if _CHECKS_DIR in item.path.parents:
            item.add_marker(pytest.mark.checks)
        if missing and item.get_closest_marker("checks"):
            item.add_marker(skip)
