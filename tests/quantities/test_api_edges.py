"""API rough edges found by the tutorial notebooks: each test names the integration-design
section it follows (3.2 roles, 3.5 where a request is measured, ...)."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q


def _pop(seed=5, n=300, sites=200, generations=3):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=60), psg.Noise(var=0.5))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.4), offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.uniform(sites, n_chrom=2, morgans=2.0),
                          founders=psg.founders.Independent(n=n), traits=arch, mating=mating,
                          seed=seed).run(generations)


@pytest.fixture(scope="module")
def pop():
    return _pop()


def _gen(pop):
    return np.asarray(pop.individuals.generation)


# -- 1. where a request is measured (design 3.5) -------------------------------------------------

def test_no_cohort_no_generation_is_the_latest_generation(pop):
    gen = _gen(pop)
    last = np.flatnonzero(gen == gen.max())
    m = Q.measure(pop, "mean(y)")
    assert m.n_units == last.size and m.n_units < pop.individuals.n
    assert m.value == pytest.approx(Q.measure(pop, "mean(y)", last).value)
    # also through a batch, a request dict and a measurement dict
    assert Q.evaluate(pop, None, ["mean(y)"])[0].n_units == last.size
    assert Q.evaluate(pop, None, [{"id": "a", "quantity": "mean(y)"}])[0].n_units == last.size


def test_a_cohort_or_a_generation_in_on_is_not_overridden(pop):
    n = pop.individuals.n
    assert Q.measure(pop, "mean(y)", np.arange(n)).n_units == n          # a named cohort: as given
    allg = pop.cohort(generations=list(range(4)))
    assert Q.measure(pop, "mean(y)", allg).n_units == n                   # every generation, asked for
    gen = _gen(pop)
    first = Q.measure(pop, "mean(y)", on={"generation": 0})
    assert first.n_units == int((gen == 0).sum())
    each = Q.measure(pop, "mean(y)", on={"generation": "each"})
    assert each.index["labels"] == [0, 1, 2, 3] and each.n_units == [int((gen == g).sum()) for g in range(4)]
    assert Q.measure(pop, "mean(y)", on={"generation": -1}).n_units == int((gen == 3).sum())


def test_a_pair_statistic_without_on_is_at_the_latest_generation(pop):
    gen = _gen(pop)
    m = Q.measure(pop, "corr(y[i], y[j]; pairs=full_siblings)")
    each = Q.measure(pop, "corr(y[i], y[j]; pairs=full_siblings)", on={"generation": "each"})
    assert m.value == pytest.approx(each.value[-1]) and m.n_units == each.n_units[-1]
    # parents and offspring across generations: the pair's date is the younger member's
    po = Q.measure(pop, "count(; pairs=parent_offspring)")
    assert po.n_units == 2 * int((gen == gen.max()).sum())     # two parents each


def test_a_study_names_its_generation_or_cohort():
    """A study spec's measurement always names one (`on` has exactly a generation or a cohort), so
    the default of 3.5 serves direct callers of the quantity API."""
    from popstatgensim.checks.executors import run_one
    from popstatgensim.study import complete
    from helpers.study_sheets import traited

    sheet = traited()
    sheet["measurements"] = [{"id": "last", "quantity": "count(; where=generation >= 0)", "on": {"generation": -1}},
                             {"id": "each", "quantity": "mean(y)", "on": {"generation": "each"}}]
    recs, errs = run_one(complete(sheet))
    assert not errs
    by_id = {r["id"]: r for r in recs}
    assert by_id["last"]["value"] == by_id["each"]["n_units"][-1]
    with pytest.raises(Exception, match="exactly one key"):
        sheet["measurements"] = [{"id": "x", "quantity": "mean(y)", "on": {}}]
        complete(sheet)


# -- 2. nested roles: the design's g[mother(father)] (design 3.2) ----------------------------------

@pytest.mark.parametrize("given, canonical", [
    ("g[mother(father)]", "g[mother(father)]"),                    # the father's mother
    ("g[father.mother]", "g[mother(father)]"),                     # the dotted walk, same person
    ("g[mother.father]", "g[father(mother)]"),                     # the mother's father
    ("g[mother(mother)]", "g[mother(mother)]"),
    ("g[mother.mother]", "g[mother(mother)]"),
    ("g[father(mother(father))]", "g[father(mother(father))]"),
    ("f_hat[mother(i)]", "f_hat[mother(i)]"),
    ("f_hat[i.mother]", "f_hat[mother(i)]"),
    ("f_hat[i.mother.father]", "f_hat[father(mother(i))]"),
    ("Theta_hat[mother, father]", "Theta_hat[mother, father]"),
    ("Theta_hat[i.mother, i.father]", "Theta_hat[mother(i), father(i)]"),
    ("Theta_hat[mother(i),father(i)]", "Theta_hat[mother(i), father(i)]"),
    ("x_m[u.mother]", "x_m[mother(u)]"),
])
def test_roles_have_one_canonical_form(given, canonical):
    assert Q.parse(f"mean({given})")["args"] == [canonical]
    d = Q.parse(f"mean({canonical})")
    assert Q.parse(Q.format(d)) == d and Q.format(d) == f"mean({canonical})"


def test_a_nested_role_reads_the_named_relative():
    """A three-generation chain, by hand: the mother of the father is the paternal grandmother."""
    from popstatgensim.population import Pedigree

    # 0 = paternal grandmother, 1 = paternal grandfather, 2 = father, 3 = mother (a founder), 4 = child
    ped = Pedigree(np.array([-1, -1, 0, -1, 3]), np.array([-1, -1, 1, -1, 2]), np.array([0, 0, 1, 0, 2]))
    ids = np.array([4])
    assert Q.values(ped, "f_hat[mother(father)]", ids).shape == (1,)      # paternal grandmother (0)
    assert Q.values(ped, "n_offspring[mother(father)]", ids)[0] == 1      # person 0 has one child
    assert Q.values(ped, "n_offspring[father(father)]", ids)[0] == 1      # person 1 has one child
    assert Q.values(ped, "n_offspring[father]", ids)[0] == 1              # the father (2): the child
    assert Q.values(ped, "n_offspring[mother]", ids)[0] == 1
    assert (Q.values(ped, "n_offspring[mother(father)] - n_offspring[father.mother]", ids) == 0).all()
    with pytest.raises(ValueError, match="without one recorded"):         # the mother's father is not recorded
        Q.values(ped, "n_offspring[father(mother)]", ids)
    with pytest.raises(ValueError, match="without one recorded"):         # the mother has no mother
        Q.values(ped, "n_offspring[mother(mother)]", ids)
    with pytest.raises(ValueError, match="role is one of"):
        Q.parse("mean(g[uncle(father)])")


# -- 3. by=generation in a pair statistic is the pair's date (design 3.5) ------------------------

def test_by_generation_in_a_pair_statistic_is_the_younger_members(pop):
    everyone = pop.cohort(generations=[0, 1, 2, 3])
    for rel in ("parent_offspring", "full_siblings", "mates", "grandparent_grandchild"):
        a = Q.measure(pop, f"count(; pairs={rel}, by=generation)", everyone)
        # the younger member is j in a lineal relation, so by=generation is by=generation[j]
        if rel in ("parent_offspring", "grandparent_grandchild"):
            b = Q.measure(pop, f"count(; pairs={rel}, by=generation[j])", everyone)
            assert a.index["labels"] == b.index["labels"] and a.value == b.value
        # and it is the split on: {generation: each} makes (the pairs whose younger member is in it)
        d = Q.measure(pop, f"count(; pairs={rel})", on={"generation": "each"})
        assert {g: v for g, v in zip(a.index["labels"], a.value) if v} == \
            pytest.approx({g: v for g, v in zip(d.index["labels"], d.value) if v})
    # members of a pair in two generations: the pair is dated by the younger
    po = Q.measure(pop, "count(; pairs=parent_offspring, by=generation)", everyone)
    assert po.index["labels"] == [1, 2, 3]
    # a pair statistic still needs a role for any other individual variable
    with pytest.raises(ValueError, match="needs a role"):
        Q.measure(pop, "count(; pairs=full_siblings, by=sex)", everyone)


# -- 4. pop.n and pop.n_latest say what they count -------------------------------------------------

def test_population_sizes_are_named(pop):
    gen = _gen(pop)
    assert pop.n == pop.individuals.n == gen.size == pop.pedigree.n            # every generation
    assert pop.n_latest == int((gen == gen.max()).sum()) == pop.cohort().n    # the latest generation
    assert pop.n > pop.n_latest and pop.n_generations == 4
    text = repr(pop)
    assert f"n={pop.n}," in text and f"n_latest={pop.n_latest}," in text


# -- 6. redraw_founders takes the study's draw index -----------------------------------------------

def test_redraw_founders_by_the_study_draw_index():
    import copy

    from popstatgensim.study import run_study
    from helpers.study_sheets import traited

    sheet = traited()
    sheet["measurements"] = []
    sheet["population"]["schedule"] = [{"generations": 2}]
    sheet["population"]["founders"]["n"] = 60
    sheet["population"]["genome"]["n_sites"] = 80
    sheet["population"]["keep_genotypes"] = "all"
    sheet["redraw"] = ["founders"]

    def study(draw):
        s = copy.deepcopy(sheet)
        s["draws"] = {"founders": draw}
        return run_study(s, measure=False).population

    haps = lambda p: p.genome.haplotypes(slice(0, p.individuals.n))
    base = study(0)
    for r in (1, 2):
        by_draw = base.redraw_founders(draw=r)
        np.testing.assert_array_equal(haps(by_draw), haps(study(r)))          # the study's founders
        assert by_draw.spec()["founder_draw"] == study(r).spec()["founder_draw"]
        np.testing.assert_array_equal(haps(by_draw), haps(base.redraw_founders(by_draw.spec()["founder_draw"])))
    np.testing.assert_array_equal(haps(base.redraw_founders(draw=0)), haps(base))   # draw 0: its own
    # a population that carries its own founder_draw combines the index with it
    keyed = base.redraw_founders(7)
    np.testing.assert_array_equal(haps(keyed.redraw_founders(draw=0)), haps(keyed))
    assert not np.array_equal(haps(keyed.redraw_founders(draw=1)), haps(base.redraw_founders(draw=1)))
    with pytest.raises(ValueError, match="one of the two"):
        base.redraw_founders()
    with pytest.raises(ValueError, match="one of the two"):
        base.redraw_founders(1, draw=1)
    with pytest.raises(ValueError, match="draw must be"):
        base.redraw_founders(draw=-1)


# -- 7. max and min have no standard error: null, with se_method none ---------------------------------

def test_max_and_min_have_a_null_se(pop):
    import json

    cohort = pop.cohort(generations=[0, 1, 2, 3])
    for req in ("max(y)", "min(y)", "max(abs(y[i] - y[j]); pairs=full_siblings)",
                "max(y; by=generation)"):
        m = Q.measure(pop, req, cohort)
        assert m.se_method == "none" or set(m.se_method) == {"none"}
        assert m.se is None or all(x is None for x in m.se), req
        d = json.loads(json.dumps(m.to_dict()))
        assert d["se"] is None or all(x is None for x in d["se"])
        assert Q.measure(pop, req, cohort).value is not None
    # a statistic that has one keeps it
    assert Q.measure(pop, "mean(y)", cohort).se > 0


# -- 8. run_study runs the study's exports ------------------------------------------------------

def test_run_study_runs_the_exports(tmp_path):
    import json

    from popstatgensim.study import run_study
    from helpers.study_sheets import traited

    sheet = traited()
    sheet["exports"] = [{"cohort": "latest", "traits": ["y"], "options": {"genotype_format": "bed"}},
                        {"cohort": "sample", "options": {"genotype_format": "bed", "by_chromosome": False}}]
    # not asked for a place: nothing is written, and the result says so
    res = run_study(sheet)
    assert res.exports == []
    # given a place, each export is a bundle in its own directory, in the spec's order
    res = run_study(sheet, exports_to=tmp_path / "x")
    assert len(res.exports) == 2
    for i in range(2):
        assert (tmp_path / "x" / f"export_{i}" / "bundle.json").is_file()
    assert json.loads((tmp_path / "x" / "export_0" / "bundle.json").read_text()) == res.exports[0]
    # write() runs them into the study directory
    out = run_study(sheet).write(tmp_path / "study", population=False)
    assert (out / "exports" / "export_1" / "bundle.json").is_file()
    # a study with no exports writes none
    plain = traited()
    assert run_study(plain, exports_to=tmp_path / "y").exports == [] and not (tmp_path / "y").exists()


# -- 9. LDSC and PRS-CS on cohorts, like greml(cohort, trait) -----------------------------------------

@pytest.fixture(scope="module")
def ld_pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=100), psg.Noise(var=0.5))
    arch.trait("z", psg.Additive(var=0.4, n_causal=100), psg.Noise(var=0.6))
    return psg.Population(genome=psg.GenomeMap.uniform(600, n_chrom=3, morgans=3.0),
                          founders=psg.founders.Independent(n=500), traits=arch,
                          seed=9).run(2)


def test_ldsc_h2_on_a_cohort_builds_its_records(ld_pop):
    from popstatgensim import estimators as est

    gwas_c, ref = ld_pop.cohort(generations=[0]), ld_pop.cohort(generations=[-1])
    by_cohort = est.ldsc_h2(gwas_c, "y", reference=ref, intercept=1.0)
    by_hand = est.ldsc_h2(gwas_c.gwas("y"), ref.ld_scores(window_cm=1.0), intercept=1.0,
                          truth={"h2": float(gwas_c.truth("y").h2["y"])})
    assert by_cohort.params == by_hand.params and by_cohort.truth == by_hand.truth
    assert by_cohort.diagnostics["trait"] == "y" and by_cohort.diagnostics["n_cohort"] == gwas_c.n
    # no reference: the GWAS cohort is its own panel; truth=False leaves the truth out
    own = est.ldsc_h2(gwas_c, "y", intercept=1.0, truth=False)
    assert own.truth in (None, {}) and "h2" in own.params
    # a finished LD Scores record can be given instead, but not both
    ld = ref.ld_scores(window_cm=1.0)
    again = est.ldsc_h2(gwas_c, "y", reference=ld, intercept=1.0)
    assert again.params == by_hand.params
    # the records form is unchanged
    assert est.ldsc_h2(gwas_c.gwas("y"), ld, intercept=1.0).params == by_hand.params


def test_ldsc_rg_and_prscs_on_a_cohort(ld_pop):
    from popstatgensim import estimators as est

    gwas_c, ref = ld_pop.cohort(generations=[0]), ld_pop.cohort(generations=[-1])
    rg = est.ldsc_rg(gwas_c, "y", "z", reference=ref, intercepts=(1, 1, None))
    hand = est.ldsc_rg(gwas_c.gwas("y"), gwas_c.gwas("z"), ref.ld_scores(window_cm=1.0),
                       intercepts=(1, 1, None))
    assert rg.params == hand.params and rg.diagnostics["trait"] == ["y", "z"]
    pgs = est.prscs(gwas_c, "y", reference=ref, block_cm=1.0, n_iter=60, n_burnin=30, seed=1)
    hand_pgs = est.prscs(gwas_c.gwas("y"), ref.ld_blocks(block_cm=1.0), n_iter=60, n_burnin=30, seed=1)
    np.testing.assert_allclose(pgs.beta if hasattr(pgs, "beta") else pgs.result.params["phi"][0],
                               hand_pgs.beta if hasattr(hand_pgs, "beta") else hand_pgs.result.params["phi"][0])
    assert pgs.result.params == hand_pgs.result.params


def test_sib_difference_sumstats_carry_their_effective_n(ld_pop):
    """Audit batch 5, #3: a sib-difference GWAS for LDSC or PRS-CS carries the population-
    equivalent N_eff of each site, not the number of people used (about 3 times too large for
    sibling pairs, so LDSC's h2 came out about a third of the truth); a trio GWAS is refused."""
    from popstatgensim import estimators as est
    from popstatgensim.estimators._cohort import _gwas

    c = ld_pop.cohort(generations=[-1])
    raw = c.gwas("y", design="sib_difference")
    ss = _gwas(c, "y", "sib_difference", None, 0)
    var_y = np.nanvar(c.phenotype("y"), ddof=1)
    want = var_y / (raw.se ** 2 * 2 * raw.freq * (1 - raw.freq))
    ok = np.isfinite(want)
    np.testing.assert_allclose(ss.n[ok], want[ok])
    assert np.median(ss.n) < 0.7 * float(np.median(raw.n))
    # the population design keeps its N
    np.testing.assert_array_equal(_gwas(c, "y", "population", None, 0).n, c.gwas("y").n)
    with pytest.raises(ValueError, match="trio"):
        est.ldsc_h2(c, "y", design="trio", intercept=1.0)
