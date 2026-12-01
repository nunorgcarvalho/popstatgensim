"""What a dense population keeps, resolved from the study (design 2.3, 3.6), and the redraws that
need it: the completed ``keep_genotypes``, the refusals, and the invariants of a draw (a traits
draw changes effects and leaves the genomes bit-identical; a founders draw changes the founders'
alleles and leaves the pedigree and the transmissions identical)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from popstatgensim.core.errors import SpecError
from popstatgensim.quantities import reads
from popstatgensim.study import complete, run_study


def trait(name="y", *extra):
    return {"name": name, "components": [{"kind": "additive", "var": 0.5, "n_causal": 20},
                                         *extra, {"kind": "noise", "var": 0.5}]}


def sheet(n_gen=6, traits=None, measurements=None, **kw):
    s = {"population": {"genome": {"kind": "unlinked_sites", "n_sites": 60},
                        "founders": {"kind": "independent", "n": 60},
                        "traits": {"traits": traits or [trait()]},
                        "seed": {"project": 3, "replicate": 0},
                        "schedule": [{"generations": n_gen - 1}]},
         "cohorts": {"last": {"generations": [-1]}},
         "measurements": measurements or [{"id": "v", "quantity": "var(g)", "on": {"generation": [-1]}}]}
    s.update(kw)
    return s


def keep(c):
    return c["population"]["keep_genotypes"]


# -- what a request reads --------------------------------------------------------------------------

def test_a_request_declares_what_it_reads():
    assert reads("var(g)") == {"needs": {"values"}, "genomes": False, "parents": False, "back": 0,
                                  "since": None, "traits": True}
    r = reads("mean(f_hat)")
    assert not r["genomes"] and not r["traits"]
    r = reads("mean(x)")                       # allele states of the individual's own generation
    assert r["genomes"] and not r["parents"]
    assert reads("mean(x[mother])")["parents"]
    assert reads({"stat": "x_perp_var"})["parents"] and not reads({"stat": "T_mean"})["parents"]


# -- resolution ---------------------------------------------------------------------------------------

def test_measurements_that_read_no_genomes_leave_the_dense_default():
    c = complete(sheet())
    assert c["population"]["storage"] == "dense" and keep(c) is None and c["redraw"] == []


def test_a_request_at_an_old_generation_that_reads_genotypes_makes_the_store_keep_it():
    m = [{"id": "p", "quantity": "mean(x)", "on": {"generation": [1]}}]
    c = complete(sheet(measurements=m))
    assert keep(c) == 5                       # generations 1..5 of 6: the latest five
    assert complete(c) == c
    m = [{"id": "p", "quantity": "mean(x)", "on": {"generation": [-1]}}]
    assert keep(complete(sheet(measurements=m))) is None                 # the default's two suffice
    m = [{"id": "p", "quantity": "mean(x[mother])", "on": {"generation": [2]}}]
    assert keep(complete(sheet(measurements=m))) == 5                    # and the parents' generation, 1
    m = [{"id": "p", "quantity": "mean(x)", "on": {"generation": [0]}}]
    assert keep(complete(sheet(measurements=m))) == "all"


def test_a_cohort_target_reads_the_generations_of_the_cohort():
    s = sheet(measurements=[{"id": "p", "quantity": "mean(x)", "on": {"cohort": "c"}}],
              cohorts={"c": {"generations": [2, 3]}})
    assert keep(complete(s)) == 4
    s["cohorts"]["c"]["with_parents"] = True
    assert keep(complete(s)) == 5


def test_an_explicit_keep_may_ask_for_more_and_is_refused_when_it_asks_for_less():
    m = [{"id": "p", "quantity": "mean(x)", "on": {"generation": [1]}}]
    s = sheet(measurements=m)
    s["population"]["keep_genotypes"] = 5
    assert keep(complete(s)) == 5
    s["population"]["keep_genotypes"] = 6                  # every generation of six
    assert keep(complete(s)) == "all"
    s["population"]["keep_genotypes"] = "all"
    assert keep(complete(s)) == "all"
    s["population"]["keep_genotypes"] = 3
    with pytest.raises(SpecError, match=r"keep_genotypes = 3 keeps the latest 3 generations, but the "
                                        r"study needs the genotypes of generations \[1\] of 6 .*the latest 5"):
        complete(s)
    # a completion is raised to the needs instead: the checks engine adds measurements to it
    base = complete(sheet())
    base["population"]["keep_genotypes"] = 3
    assert keep(complete({**base, "measurements": m})) == 5


def test_a_mosaic_store_keeps_every_record_and_is_not_resolved():
    s = sheet(measurements=[{"id": "p", "quantity": "mean(x)", "on": {"generation": [1]}}])
    s["population"]["genome"] = {"kind": "uniform", "n_sites": 60, "n_chrom": 2, "morgans": 1.0}
    assert keep(complete(s)) is None


def test_the_seed_does_not_depend_on_what_the_study_asks_of_the_retention():
    a = complete(sheet())
    b = complete(sheet(measurements=[{"id": "p", "quantity": "mean(x)", "on": {"generation": [1]}}]))
    c = complete(sheet(redraw=["traits"]))
    assert a["population"]["seed"] == b["population"]["seed"] == c["population"]["seed"]


# -- redraw: traits ----------------------------------------------------------------------------------------

def test_a_traits_redraw_keeps_what_the_measured_traits_need():
    c = complete(sheet(redraw=["traits"], draws={"traits": 1}))
    assert c["redraw"] == ["traits"] and keep(c) is None            # y is measured in the last generation only
    m = [{"id": "v", "quantity": "var(g)", "on": {"generation": [2, 4]}}]
    assert keep(complete(sheet(redraw=["traits"], measurements=m))) == 4          # generations 2..5
    m = [{"id": "v", "quantity": "var(g)", "on": {"generation": "each"}}]
    assert keep(complete(sheet(redraw=["traits"], measurements=m))) == "all"
    # without the redraw a measurement of values asks the store for nothing
    assert keep(complete(sheet(measurements=[{"id": "v", "quantity": "var(g)", "on": {"generation": [2]}}]))) is None


def test_a_component_that_reads_the_parents_genotypes_needs_the_previous_generation():
    parental = trait("y", {"kind": "parental_genetic", "var": 0.2, "n_causal": 10})
    m = [{"id": "v", "quantity": "var(g)", "on": {"generation": [3]}}]
    assert keep(complete(sheet(traits=[parental], redraw=["traits"], measurements=m))) == 4   # 2..5
    plain = [trait()]
    assert keep(complete(sheet(traits=plain, redraw=["traits"], measurements=m))) == 3        # 3..5


def test_a_component_that_reads_the_parents_values_needs_every_earlier_generation():
    vertical = trait("y", {"kind": "transmission", "source": "y", "coef": 0.3})
    m = [{"id": "v", "quantity": "var(y)", "on": {"generation": [3]}}]
    assert keep(complete(sheet(traits=[vertical], redraw=["traits"], measurements=m))) == "all"
    # a trait that refers to such a trait inherits the need
    other = {"name": "z", "components": [{"kind": "additive", "var": 0.5, "n_causal": 10},
                                         {"kind": "causal", "source": "y", "coef": 0.2}]}
    m = [{"id": "v", "quantity": "var(z)", "args": {"trait": "z"}, "on": {"generation": [3]}}]
    assert keep(complete(sheet(traits=[vertical, other], redraw=["traits"], measurements=m))) == "all"


def test_a_completed_study_is_idempotent_under_a_redraw():
    m = [{"id": "v", "quantity": "var(g)", "on": {"generation": [2, 4]}}]
    c = complete(sheet(redraw=["traits"], measurements=m, draws={"traits": 3}))
    assert complete(c) == c and c["redraw"] == ["traits"]


# -- refusals --------------------------------------------------------------------------------------------

def test_a_draw_without_its_redraw_is_refused_for_every_level():
    for level in ("traits", "founders"):
        with pytest.raises(SpecError, match=rf"draws.{level} = 2: .*`redraw: \[{level}\]`"):
            complete(sheet(draws={level: 2}))
    complete(sheet(draws={"cohort": 2}))                         # the cohort level needs none
    with pytest.raises(SpecError, match="redraw lists each of"):
        complete(sheet(redraw=["cohort"]))


def assortative(traits=None):
    s = sheet(traits=traits)
    s["population"]["schedule"] = [{"generations": 2}, {"generations": 3, "mating": {
        "assortment": {"on": "y", "r": 0.4}}}]
    return s


def test_redrawing_traits_is_refused_when_no_trait_can_move():
    with pytest.raises(SpecError, match=r"redraw: \[traits\] but y \(it drives mating\) cannot leave the "
                                        r"population.*replicate populations"):
        complete({**assortative(), "redraw": ["traits"]})
    complete(assortative())                                      # without the redraw it is fine


def test_a_redraw_covers_the_traits_that_can_move_and_leaves_the_driving_one():
    s = {**assortative([trait("y"), trait("z")]), "redraw": ["traits"]}
    c = complete(s)
    assert c["redraw"] == ["traits"] and c["redraw_traits"] == ["z"]
    assert [t["name"] for t in c["population"]["traits"]["traits"]] == ["y", "z"]   # the sheet's own traits
    assert complete(c) == c                                                          # idempotent
    # the recorded field is part of the complete spec, so of its digest
    from popstatgensim.study import digest

    assert digest(c) != digest({k: v for k, v in c.items() if k != "redraw_traits"})
    assert "redraw_traits" not in complete(assortative([trait("y"), trait("z")]))   # no traits redraw


def test_a_redraw_with_only_explicit_effects_moving_still_has_nothing_to_cover_when_one_is_stuck():
    z = trait("z")
    z["components"][0].pop("n_causal")
    z["components"][0]["effects"] = [0.1] * 60
    with pytest.raises(SpecError, match=r"redraw: \[traits\] but y \(it drives mating\)"):
        complete({**assortative([trait("y"), z]), "redraw": ["traits"]})


def test_redrawing_traits_is_refused_when_effects_are_correlated_with_a_driving_trait():
    z = trait("z")
    s = assortative([trait("y"), z])
    s["population"]["traits"]["correlations"] = [{"a": "y.additive", "b": "z.additive", "r": 0.5}]
    with pytest.raises(SpecError, match=r"redraw: \[traits\] but .*correlated with another trait's"):
        complete({**s, "redraw": ["traits"]})
    # a third trait that is neither driving nor correlated can still be redrawn
    s["population"]["traits"]["traits"].append(trait("w"))
    assert complete({**s, "redraw": ["traits"]})["redraw_traits"] == ["w"]


def test_a_driving_trait_with_explicit_effects_has_nothing_to_redraw():
    y = trait("y")
    y["components"][0].pop("n_causal")
    y["components"][0]["effects"] = [0.1] * 60
    c = complete({**assortative([y, trait("z")]), "redraw": ["traits"]})
    assert c["redraw"] == ["traits"]


def test_redrawing_founders_is_refused_while_a_trait_drives_mating():
    with pytest.raises(SpecError, match=r"redraw: \[founders\] but y drives mating"):
        complete({**assortative(), "redraw": ["founders"]})


# -- what a draw changes ----------------------------------------------------------------------------------

def _haps(p, last=False):
    n = p.individuals.n
    return p.genome.haplotypes(slice(n - 60, n) if last else slice(0, n))


def test_a_traits_draw_changes_the_effects_and_leaves_the_genotypes_bit_identical():
    m = [{"id": "v", "quantity": "var(g)", "on": {"generation": [-1]}}]
    base = sheet(redraw=["traits"], measurements=m)
    zero, one = (run_study({**copy.deepcopy(base), "draws": {"traits": r}}, measure=False).population
                 for r in (0, 1))
    np.testing.assert_array_equal(_haps(one, True), _haps(zero, True))      # the genomes are those of the run
    assert not np.array_equal(one.architecture.effects("y.additive")[1],
                              zero.architecture.effects("y.additive")[1])
    last = slice(one.individuals.n - 60, one.individuals.n)
    assert not np.array_equal(one.values.get("y")[last], zero.values.get("y")[last])
    # draw 0 is the draw the trait has when declared at construction
    plain = run_study(sheet(measurements=m), measure=False).population
    np.testing.assert_array_equal(zero.values.get("y")[last], plain.values.get("y")[last])
    np.testing.assert_array_equal(zero.individuals.mother, plain.individuals.mother)


def test_a_traits_draw_redraws_z_and_keeps_the_driving_y_with_the_genomes():
    m = [{"id": "v", "quantity": "var(g)", "on": {"generation": [-1]}, "args": {"trait": "z"}}]
    base = {**assortative([trait("y"), trait("z")]), "redraw": ["traits"], "measurements": m}
    zero, one = (run_study({**copy.deepcopy(base), "draws": {"traits": r}}, measure=False).population
                 for r in (0, 1))
    np.testing.assert_array_equal(_haps(one, True), _haps(zero, True))
    np.testing.assert_array_equal(one.architecture.effects("y.additive")[1], zero.architecture.effects("y.additive")[1])
    assert not np.array_equal(one.architecture.effects("z.additive")[1], zero.architecture.effects("z.additive")[1])


def test_a_founders_draw_changes_the_founder_alleles_and_leaves_pedigree_and_transmissions():
    base = {**sheet(), "redraw": ["founders"]}
    base["population"]["keep_genotypes"] = "all"
    zero = run_study({**base, "draws": {"founders": 0}}, measure=False).population
    one = run_study({**base, "draws": {"founders": 1}}, measure=False).population
    n0 = zero.individuals.generation_sizes[0]
    assert not np.array_equal(_haps(one)[:n0], _haps(zero)[:n0])
    for col in ("generation", "sex", "mother", "father"):
        np.testing.assert_array_equal(getattr(one.individuals, col), getattr(zero.individuals, col))
    for g in range(1, zero.n_generations):
        assert one.genome.transmission(g) == zero.genome.transmission(g)


# -- exports are a section of the study: what a bundle reads is retained -------------------------------

def test_an_export_of_an_early_generation_is_retained():
    early = {"cohorts": {"last": {"generations": [-1]}, "first": {"generations": [0]}},
             "measurements": [{"id": "m", "quantity": "mean(f_hat)", "on": {"generation": [-1]}}]}
    without = complete(sheet(n_gen=6, **early))
    assert keep(without) is None                      # nothing reads old genotypes
    with_export = complete(sheet(n_gen=6, exports=[{"cohort": "first", "traits": ["y"],
                                                    "options": {"genotype_format": "bed"}}],
                                 **early))
    assert keep(with_export) in ("all", 6)            # the bundle of generation 0 needs all six
    assert with_export["exports"][0]["cohort"] == "first"
    assert complete(with_export) == with_export       # idempotent
    # a too small explicit keep_genotypes is refused, naming the need
    s = sheet(n_gen=6, exports=[{"cohort": "first"}], **early)
    s["population"]["keep_genotypes"] = 2
    with pytest.raises(SpecError, match="keep_genotypes"):
        complete(s)


def test_a_study_without_exports_keeps_its_complete_spec():
    c = complete(sheet())
    assert "exports" not in c
    assert complete(sheet(exports=[])) == c
    with pytest.raises(SpecError, match="not a cohort"):
        complete(sheet(exports=[{"cohort": "nope"}]))
