"""Tests of core/spec.py, written around the kinds of specs later layers will define."""

import dataclasses
import json
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from popstatgensim.core import Spec, SpecError, field

# --- Example 1: a trait whose components are of different kinds, one holding arrays -----------


class Component(Spec, abstract=True):
    """Base of trait components (abstract: needs a kind)."""

    pin: bool = False


class Additive(Component, kind="additive"):
    var: float
    n_causal: int | None = None
    frac_causal: float | None = None
    alpha: float = -1.0

    def validate(self):
        if self.var < 0:
            raise ValueError(f"var must be >= 0, got {self.var}")
        if self.n_causal is not None and self.frac_causal is not None:
            raise ValueError("give n_causal or frac_causal, not both")


class FixedEffects(Component, kind="fixed_effects"):
    """User-supplied per-allele effects at given sites."""

    sites: NDArray[np.int64]
    beta: NDArray[np.float64]

    def validate(self):
        if self.sites.shape != self.beta.shape:
            raise ValueError(f"sites and beta differ in shape: {self.sites.shape} vs {self.beta.shape}")


class ParentTransmission(Component, kind="transmission"):
    coef: float
    relative: Literal["parents_mean", "mother", "father"] = "parents_mean"
    source_trait: str | None = None


class Noise(Component, kind="noise"):
    var: float = 1.0


class Link(Spec, abstract=True):
    pass


class Identity(Link, kind="identity"):
    pass


class Liability(Link, kind="liability"):
    prevalence: float

    def validate(self):
        if not 0 < self.prevalence < 1:
            raise ValueError(f"prevalence must be in (0, 1), got {self.prevalence}")


class Trait(Spec):
    name: str
    components: tuple[Component, ...]
    link: Link = Identity()


class Architecture(Spec):
    traits: tuple[Trait, ...]
    genetic_corr: dict[str, float] = field(default_factory=dict)


# --- Example 2: a mating model with a nested family-size distribution --------------------------


class FamilySize(Spec, abstract=True):
    pass


class Poisson(FamilySize, kind="poisson"):
    mean: float = 2.0


class Pmf(FamilySize, kind="pmf"):
    probs: NDArray[np.float64]

    def validate(self):
        if np.any(self.probs < 0) or not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("probs must be non-negative and sum to 1")


class Mating(Spec, abstract=True):
    family_size: FamilySize = Poisson()
    n_rounds: int = 1


class RandomMating(Mating, kind="random"):
    pass


class Assortative(Mating, kind="assortative"):
    traits: tuple[str, ...]
    target_r: float
    weights: NDArray[np.float64] | None = None


# --- helpers ---------------------------------------------------------------------------------


def _plain_json(x):
    if isinstance(x, dict):
        return all(isinstance(k, str) and _plain_json(v) for k, v in x.items())
    if isinstance(x, list):
        return all(map(_plain_json, x))
    return x is None or type(x) in (bool, int, float, str)


def _roundtrip(spec, cls):
    d = spec.to_dict()
    assert _plain_json(d)
    return cls.from_dict(json.loads(json.dumps(d)))


@pytest.fixture
def arch():
    height = Trait(
        name="height",
        components=(
            Additive(var=0.4, n_causal=1000),
            FixedEffects(sites=np.array([3, 17, 40]), beta=np.array([0.1, -0.2, 0.05])),
            ParentTransmission(coef=0.2, relative="mother"),
            Noise(var=0.4),
        ),
    )
    disease = Trait(
        name="disease",
        components=[{"kind": "additive", "var": 0.3, "frac_causal": 0.01}, {"kind": "noise"}],
        link={"kind": "liability", "prevalence": 0.05},
    )
    return Architecture(traits=(height, disease), genetic_corr={"height:disease": np.float32(0.25)})


# --- round trip ------------------------------------------------------------------------------


def test_nested_polymorphic_roundtrip(arch):
    back = _roundtrip(arch, Architecture)
    assert back == arch and hash(back) == hash(arch)
    comps = back.traits[0].components
    assert [type(c) for c in comps] == [Additive, FixedEffects, ParentTransmission, Noise]
    assert comps[1].sites.dtype == np.int64 and comps[1].beta.dtype == np.float64
    assert isinstance(back.traits[1].link, Liability) and back.traits[1].link.prevalence == 0.05
    assert isinstance(back.traits, tuple) and isinstance(back.traits[0].components, tuple)


def test_to_dict_is_plain_json_with_kind_first(arch):
    d = arch.to_dict()
    assert "kind" not in d  # Architecture is not polymorphic
    comp = d["traits"][0]["components"][1]
    assert list(comp)[0] == "kind" and comp["kind"] == "fixed_effects"
    assert comp["sites"] == [3, 17, 40]
    assert type(d["genetic_corr"]["height:disease"]) is float  # numpy scalar converted


def test_mating_roundtrip_and_abstract_field_default():
    m = Assortative(traits=["height", "edu"], target_r=0.3, weights=[0.5, 0.5],
                    family_size={"kind": "pmf", "probs": [0.2, 0.3, 0.5]})
    back = _roundtrip(m, Mating)
    assert back == m and isinstance(back, Assortative) and isinstance(back.family_size, Pmf)
    r = _roundtrip(RandomMating(), Mating)
    assert r == RandomMating() and r.family_size == Poisson(mean=2.0)


def test_from_dict_on_concrete_class_needs_no_kind():
    assert Additive.from_dict({"var": 1}) == Additive(var=1.0)
    assert Trait.from_dict({"name": "y", "components": []}).link == Identity()


def test_nan_and_int_coercion():
    a = Additive.from_dict({"kind": "additive", "var": 0.5, "n_causal": 1e5})
    assert a.n_causal == 100000 and type(a.n_causal) is int
    f = FixedEffects(sites=[1], beta=[np.nan])
    assert _roundtrip(f, Component) == f  # NaN compares equal inside specs


# --- immutability ----------------------------------------------------------------------------


def test_frozen_and_arrays_read_only():
    f = FixedEffects(sites=[1, 2], beta=[0.1, 0.2])
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.beta = np.zeros(2)
    with pytest.raises(ValueError):
        f.beta[0] = 1.0
    src = np.array([0.1, 0.2])
    g = FixedEffects(sites=[1, 2], beta=src)
    src[0] = 9.0  # the spec took a copy
    assert g.beta[0] == 0.1


def test_keyword_only():
    with pytest.raises(TypeError):
        Noise(1.0)


def test_replace_revalidates():
    a = Additive(var=0.5)
    assert a.replace(var=0.2) == Additive(var=0.2) and a.var == 0.5
    with pytest.raises(SpecError, match="var must be >= 0"):
        a.replace(var=-1)
    with pytest.raises(SpecError, match=r"unknown field 'n_casual'.*did you mean 'n_causal'"):
        a.replace(n_casual=3)


# --- error messages --------------------------------------------------------------------------


def _manifest(**overrides):
    comp = {"kind": "additive", "var": 0.5, **overrides}
    return {"traits": [{"name": "y", "components": [{"kind": "noise"}, comp]}]}


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"var": "0.5"}, r"Architecture.traits\[0\].components\[1\].var: expected float, got str '0.5'"),
        ({"var": -1}, r"Architecture.traits\[0\].components\[1\]: var must be >= 0, got -1.0"),
        ({"n_casual": 10}, r"components\[1\]: unknown key 'n_casual' for Additive.*did you mean 'n_causal'"),
        ({"kind": "addtive"}, r"components\[1\]: unknown kind 'addtive' for Component.*did you mean 'additive'"),
        ({"n_causal": 2.5}, r"components\[1\].n_causal: expected int, got float 2.5"),
        ({"var": True}, r"components\[1\].var: expected float, got bool True"),
        ({"n_causal": 10, "frac_causal": 0.1}, r"components\[1\]: give n_causal or frac_causal"),
    ],
)
def test_nested_error_messages_name_the_location(overrides, message):
    with pytest.raises(SpecError, match=message):
        Architecture.from_dict(_manifest(**overrides))


def test_missing_kind_and_missing_field():
    with pytest.raises(SpecError, match=r"components\[0\]: missing 'kind' for Component; one of"):
        Trait.from_dict({"name": "y", "components": [{"var": 1.0}]})
    with pytest.raises(SpecError, match=r"missing required field 'var' of Additive"):
        Trait.from_dict({"name": "y", "components": [{"kind": "additive"}]})


def test_literal_and_array_errors():
    with pytest.raises(SpecError, match=r"relative: unknown value 'mom'.*'mother'"):
        ParentTransmission(coef=0.1, relative="mom")
    with pytest.raises(SpecError, match=r"beta: expected a rectangular numeric array"):
        FixedEffects(sites=[1, 2], beta=[[1.0], [2.0, 3.0]])
    with pytest.raises(SpecError, match=r"sites: expected an array of int64, got float64"):
        FixedEffects(sites=[1.5], beta=[1.0])
    with pytest.raises(SpecError, match=r"sites and beta differ in shape"):
        FixedEffects(sites=[1, 2], beta=[1.0])


def test_abstract_cannot_be_built():
    with pytest.raises(SpecError, match=r"Component: is abstract; use one of its kinds"):
        Component()
    with pytest.raises(SpecError, match=r"expected Link or a dict for it|expected Link"):
        Trait(name="y", components=(), link="liability")


def test_non_json_value_in_untyped_field_is_reported_on_dump():
    class Holder(Spec):
        payload: object = None

    with pytest.raises(SpecError, match=r"Holder.payload: set .* cannot be written to JSON"):
        Holder(payload={1, 2}).to_dict()


# --- validation hooks and class definition rules ---------------------------------------------


def test_every_validate_in_the_hierarchy_runs():
    calls = []

    class Base(Spec, abstract=True):
        x: float = 0.0

        def validate(self):
            calls.append("base")

    class Child(Base, kind="child"):
        y: float = 0.0

        def validate(self):
            calls.append("child")

    Child()
    assert calls == ["base", "child"]


def test_kinds_are_unique_within_a_family_only():
    class Other(Spec, abstract=True):
        pass

    class OtherAdditive(Other, kind="additive"):  # same tag, different family: fine
        pass

    assert Other.from_dict({"kind": "additive"}) == OtherAdditive()
    with pytest.raises(TypeError, match="kind 'noise' of .* is already used by"):
        class Noise2(Component, kind="noise"):
            pass


def test_definition_mistakes_are_caught():
    with pytest.raises(TypeError, match="define validate"):
        class Bad(Spec):
            def __post_init__(self):
                pass
    with pytest.raises(TypeError, match="'kind'"):
        class Bad2(Spec):
            kind: str = "x"


# --- repr, equality, hashing -----------------------------------------------------------------


def test_repr_shows_non_defaults_and_summarizes_large_arrays(arch):
    assert repr(Additive(var=0.5)) == "Additive(var=0.5)"
    assert repr(Noise()) == "Noise()"
    big = FixedEffects(sites=np.arange(100), beta=np.zeros(100))
    assert repr(big) == "FixedEffects(sites=<array int64 (100,)>, beta=<array float64 (100,)>)"
    assert eval(repr(Trait(name="y", components=(Additive(var=0.5), Noise())))) == Trait(
        name="y", components=(Additive(var=0.5), Noise()))
    assert "Liability(prevalence=0.05)" in repr(arch)


def test_equality_and_hash():
    a = FixedEffects(sites=[1, 2], beta=[0.1, 0.2])
    b = FixedEffects(sites=np.array([1, 2]), beta=(0.1, 0.2))
    assert a == b and hash(a) == hash(b) and len({a, b}) == 1
    assert a != FixedEffects(sites=[1, 2], beta=[0.1, 0.3])
    assert Noise(var=1.0) != Additive(var=1.0)
    assert Poisson() == Poisson(mean=2)


def test_any_and_bare_tuple_fields_are_not_type_checked():
    from typing import Any

    class Loose(Spec):
        x: Any = None
        items: tuple = ()

    a = Loose(x=1, items=(1, "a", 2.5))
    assert a.x == 1 and a.items == (1, "a", 2.5)
    assert Loose.from_dict(a.to_dict()) == a


def test_static_signatures_are_visible_to_type_checkers():
    """Spec is marked with typing.dataclass_transform in a form pyright/Pylance can follow, and
    the component classes expose their fields as keyword-only parameters."""
    import inspect
    import sys

    import popstatgensim as psg
    from popstatgensim.core.spec import Spec

    if sys.version_info >= (3, 11):
        assert Spec.__dataclass_transform__["kw_only_default"] is True
    params = inspect.signature(psg.Additive).parameters
    assert {"var", "n_causal", "name"} <= set(params)
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params.values())


# --- K2: per-class coercer plan gives exactly the generic coercion ---------------------------


def test_cached_coercers_match_generic_coerce():
    from popstatgensim.core import spec as spec_mod

    values = [1, 1.0, 2.5, True, np.int64(3), np.float32(0.5), "a", None, 1e5, float("nan"), [1]]
    for tp in (float, int, bool, str, int | None):
        coerce = spec_mod._coercer(tp)
        for v in values:
            try:
                want = spec_mod._coerce(v, tp, "loc")
            except SpecError as e:
                with pytest.raises(SpecError, match=str(e.detail)[:20]):
                    coerce(v, "loc")
                continue
            got = coerce(v, "loc")
            assert type(got) is type(want)
            assert got == want or (got != got and want != want)


def test_plan_is_built_once_per_class():
    from popstatgensim.core import spec as spec_mod

    class P(Spec):
        x: float = 1.0

    P(), P(x=2)
    plan = P.__dict__["_plan_cache"]
    P(x=3)
    assert P.__dict__["_plan_cache"] is plan
    assert spec_mod._plan(P) is plan
