"""Tests of core/errors.py."""

import math

import pytest

from popstatgensim.core import (
    MissingDataError,
    OptionalDependencyError,
    PedigreeError,
    PopStatGenError,
    SpecError,
    require,
)


def test_hierarchy_keeps_builtin_bases():
    assert issubclass(SpecError, (PopStatGenError, ValueError))
    assert issubclass(PedigreeError, PopStatGenError) and issubclass(PedigreeError, ValueError)
    assert issubclass(MissingDataError, PopStatGenError) and issubclass(MissingDataError, LookupError)
    assert issubclass(OptionalDependencyError, PopStatGenError)
    assert issubclass(OptionalDependencyError, ImportError)


def test_require_returns_the_module():
    assert require("math", "plot") is math


def test_require_names_the_extra():
    with pytest.raises(OptionalDependencyError, match=r"pip install 'popstatgensim\[plot\]'") as e:
        require("surely_not_a_real_module_xyz", "plot")
    assert "surely_not_a_real_module_xyz" in str(e.value)
    assert isinstance(e.value.__cause__, ImportError)
