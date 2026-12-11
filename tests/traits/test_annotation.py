"""Per-site functional annotation: the declared effect law, the rademacher sign draw and the
structural predicates that effects are a function of annotation and sign only."""

from dataclasses import dataclass, field

import numpy as np
import pytest

from popstatgensim.checks.core.records import Verdict
from popstatgensim.checks.predicates import evaluate
from popstatgensim.core import Streams
from popstatgensim.genome import GenomeMap
from popstatgensim.traits import Additive, Architecture, Noise
from popstatgensim.traits.effects import declared_variance, effect_distribution_kurtosis

M = 600


@dataclass
class Founders:
    freq: np.ndarray
    site_attrs: dict = field(default_factory=dict)


def realize(comp, site_attrs=None, seed=3, p0=None):
    p0 = np.random.default_rng(0).uniform(0.05, 0.95, M) if p0 is None else p0
    arch = Architecture().trait("t", comp, Noise(var=1))
    real = arch.realize(GenomeMap.unlinked_sites(M), Founders(p0, site_attrs or {}), Streams(seed))
    return p0, real.effects("t", "additive")


def classes():
    return np.where(np.arange(M) % 3 == 0, "coding", "other")


def test_default_is_unchanged_without_annotation():
    a = realize(Additive(var=0.4, n_causal=100))[1]
    b = realize(Additive(var=0.4, n_causal=100), {"annotation": classes()})[1]
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_rademacher_effect_is_sign_times_declared_scale():
    ann = classes()
    comp = Additive(var=0.4, n_causal=200, dist="rademacher", annotation="ann", calibrate="none",
                    class_variance={"coding": 4.0}, class_alpha={"coding": 0.0})
    p0, (s, b) = realize(comp, {"ann": ann})
    f = declared_variance(comp, s, p0, {"ann": ann})
    c = b[0] / np.sign(b[0]) / np.sqrt(f[0])                  # one common calibration factor
    assert np.allclose(np.abs(b), c * np.sqrt(f), rtol=1e-12)
    coding = ann[s] == "coding"
    # the coding class has variance 4 and no frequency dependence, the rest 1 and alpha = -1
    h = 2 * p0[s] * (1 - p0[s])
    assert np.allclose(f[coding], 4.0) and np.allclose(f[~coding], h[~coding] ** -1.0)
    assert set(np.sign(b)) == {-1.0, 1.0}


def test_genic_calibration_hits_var_under_annotation():
    ann = classes()
    comp = Additive(var=0.3, n_causal=150, dist="normal", annotation="ann",
                    class_variance={"coding": 9.0})
    p0, (s, b) = realize(comp, {"ann": ann})
    assert np.isclose(np.sum(2 * p0[s] * (1 - p0[s]) * b**2), 0.3, rtol=1e-12)


def test_magnitude_is_a_function_of_annotation_across_seeds():
    ann = classes()
    comp = Additive(var=0.4, dist="rademacher", annotation="ann", calibrate="none",
                    class_variance={"coding": 4.0})
    mags = [np.abs(realize(comp, {"ann": ann}, seed=k)[1][1]) for k in (1, 2)]
    assert np.array_equal(mags[0], mags[1])                   # same sites (all), same magnitudes
    signs = [np.sign(realize(comp, {"ann": ann}, seed=k)[1][1]) for k in (1, 2)]
    assert not np.array_equal(*signs)


def test_sign_is_independent_of_annotation():
    ann = classes()
    comp = Additive(var=0.4, dist="rademacher", annotation="ann", calibrate="none")
    sg = np.sign(realize(comp, {"ann": ann}, seed=5)[1][1])
    for lab in ("coding", "other"):
        mean = sg[ann == lab].mean()
        assert abs(mean) < 4 / np.sqrt((ann == lab).sum())


def test_missing_column_and_bad_declarations():
    with pytest.raises(ValueError, match="not a column"):
        realize(Additive(var=0.4, annotation="nope"), {"ann": classes()})
    with pytest.raises(ValueError, match="need annotation"):
        Additive(var=0.4, class_variance={"a": 2.0})
    with pytest.raises(ValueError, match="not both"):
        Additive(annotation="ann", effects=np.ones(3))
    assert effect_distribution_kurtosis("rademacher") == 1.0


def test_annotation_declaration_roundtrips_through_dict():
    from popstatgensim.traits.components import Component
    c = Additive(var=1, annotation="ann", class_variance={"a": 2.0}, class_alpha={"a": 0.0})
    assert Component.from_dict(c.to_dict()) == c


# --- structural predicates -------------------------------------------------------------------------

def study(comp):
    return {"schema": "psgs.study/1", "population": {
        "genome": {"kind": "unlinked", "n_sites": 50},
        "founders": {"kind": "independent", "n": 100, "afs": ["uniform", 0.05, 0.95]},
        "traits": {"y": {"components": [comp.to_dict(), Noise(var=0.5).to_dict()], "link": None}},
        "mating": {"assortment": None}, "structure": None, "schedule": [{"generations": 2}]},
        "cohorts": {}, "measurements": []}


FN = {"named": "effects.function_of_annotation_and_sign"}
SIGN = {"named": "effects.sign_independent_of_annotation"}


def test_function_of_annotation_and_sign_predicate():
    ok = Additive(var=0.5, dist="rademacher", annotation="ann", calibrate="none")
    assert evaluate(FN, study(ok)).verdict is Verdict.HOLDS
    assert evaluate(FN, study(Additive(var=0.5, dist="rademacher", annotation="ann"))).verdict \
        is Verdict.HOLDS                                       # genic: magnitudes only
    for bad in (Additive(var=0.5, dist="rademacher"),                      # no annotation
                Additive(var=0.5, dist="normal", annotation="ann"),         # random magnitude
                Additive(var=0.5, dist="equal", annotation="ann"),          # sign not a fair coin
                Additive(var=0.5, dist="rademacher", annotation="ann", calibrate="realized")):
        out = evaluate(FN, study(bad))
        assert out.verdict is Verdict.VIOLATED and out.because


def test_sign_independent_of_annotation_predicate():
    for comp in (Additive(var=0.5, dist="rademacher", annotation="ann"),
                 Additive(var=0.5, dist="normal", annotation="ann", class_variance={"a": 2.0}),
                 Additive(var=0.5)):
        assert evaluate(SIGN, study(comp)).verdict is Verdict.BY_CONSTRUCTION
    for comp in (Additive(var=0.5, dist="equal", annotation="ann"),
                 Additive(var=0.5, dist="equal_symmetric", annotation="ann"),
                 Additive(var=0.5, dist="rademacher", annotation="ann", calibrate="realized"),
                 Additive(effects=np.ones(50))):
        assert evaluate(SIGN, study(comp)).verdict is Verdict.VIOLATED
