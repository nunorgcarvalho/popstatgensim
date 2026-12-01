"""Effect redraws (draw keys), founder redraws under fixed transmissions, designed pedigrees."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from helpers.populations import simple_arch, small_population

import popstatgensim as psg
from popstatgensim.core.errors import SpecError
from popstatgensim.simulation.designed import read_pedigree
from popstatgensim.study import complete
from popstatgensim.study.spec import AddedTrait, PopulationSpec

COMPONENTS = (psg.Additive(var=0.5, n_causal=100), psg.Noise(var=0.5))


def haps(pop):
    return pop.genome.haplotypes(slice(0, pop.individuals.n))


def effects(pop, label="y.additive"):
    return pop.architecture.state()["effects"][label]


# -- effect redraws: draw keys -----------------------------------------------------------------

def test_draw_key_redraws_effects_and_leaves_genomes_bit_identical():
    base = small_population(generations=2, seed=3)
    pops = {}
    for key in (None, 0, 1, 1):
        p = small_population(generations=2, seed=3)
        p.add_trait("y", *COMPONENTS, draw_key=key)
        pops[len(pops)] = p
    unkeyed, k0, k1, k1b = pops[0], pops[1], pops[2], pops[3]
    for p in pops.values():                       # genomes untouched by any added trait
        np.testing.assert_array_equal(haps(p), haps(base))
    sites = [effects(p)[0] for p in (unkeyed, k0, k1)]
    betas = [effects(p)[1] for p in (unkeyed, k0, k1)]
    assert not np.array_equal(sites[0], sites[1]) and not np.array_equal(sites[1], sites[2])
    np.testing.assert_array_equal(effects(k1)[1], effects(k1b)[1])      # the same key repeats
    np.testing.assert_array_equal(effects(k1)[0], effects(k1b)[0])
    np.testing.assert_array_equal(k1.values.get("y"), k1b.values.get("y"))
    assert not np.allclose(k0.values.get("y"), k1.values.get("y"))
    for b in betas:
        assert b.size == 100


def test_unkeyed_added_trait_is_the_construction_draw():
    arch = psg.Architecture()
    arch.trait("y", *COMPONENTS)
    a = small_population(traits=arch, generations=1, seed=5)
    b = small_population(generations=1, seed=5)
    b.add_trait("y", *COMPONENTS)
    np.testing.assert_array_equal(effects(a)[1], effects(b)[1])


def test_draw_key_validation_and_record():
    p = small_population(seed=1)
    with pytest.raises(ValueError, match="draw_key"):
        p.add_trait("y", *COMPONENTS, draw_key=-1)
    with pytest.raises(ValueError, match="draw_key"):
        p.add_trait("y", *COMPONENTS, draw_key=True)
    p.add_trait("y", *COMPONENTS, draw_key=2)
    assert p.added_traits[0]["draw_key"] == 2
    with pytest.raises(ValueError, match="draw_key"):
        AddedTrait.from_dict({"trait": p.added_traits[0]["trait"], "draw_key": -3})


def test_draw_key_through_the_spec_and_run_study():
    base = {"genome": {"kind": "unlinked_sites", "n_sites": 300},
            "founders": {"kind": "independent", "n": 60}, "seed": 4,
            "traits": {"traits": []}, "keep_genotypes": "all", "schedule": [{"generations": 2}]}
    trait = {"name": "y", "components": [{"kind": "additive", "name": "additive", "var": 0.5,
                                           "n_causal": 50}, {"kind": "noise", "name": "noise", "var": 0.5}]}
    sheet = {"population": {**base, "added_traits": [{"trait": trait, "draw_key": 7}]}}
    c = complete(sheet)
    assert c["population"]["added_traits"][0]["draw_key"] == 7
    assert complete(c) == c
    unkeyed = complete({"population": {**base, "added_traits": [{"trait": trait}]}})
    assert unkeyed["population"]["added_traits"][0]["draw_key"] is None
    pop = psg.Population.from_spec(PopulationSpec.from_dict(c["population"]))
    assert pop.spec() == c["population"]
    other = psg.Population.from_spec(PopulationSpec.from_dict(unkeyed["population"]))
    np.testing.assert_array_equal(haps(pop), haps(other))
    assert not np.array_equal(effects(pop)[1], effects(other)[1])


# -- founder redraws under fixed transmissions ----------------------------------------------------

def test_redraw_founders_keeps_pedigree_and_transmissions_and_changes_alleles():
    pop = small_population(generations=3, seed=2, traits=simple_arch(), demes=1, n=120)
    before = haps(pop).copy()
    r = pop.redraw_founders(1)
    np.testing.assert_array_equal(haps(pop), before)           # the original is untouched
    for col in ("generation", "sex", "mother", "father", "union", "deme"):
        np.testing.assert_array_equal(getattr(r.individuals, col), getattr(pop.individuals, col))
    for g in range(1, 4):
        assert r.genome.transmission(g) == pop.genome.transmission(g)
    assert r.n_generations == 4 and r.log[-1]["generation"] == 3
    assert not np.array_equal(haps(r), before)
    assert r.founders.haplotypes is not pop.founders.haplotypes
    # alleles follow the same copying: a redraw is a different founder draw, not new meioses
    again = pop.redraw_founders(1)
    np.testing.assert_array_equal(haps(again), haps(r))
    np.testing.assert_array_equal(again.values.get("y"), r.values.get("y"))
    other = pop.redraw_founders(2)
    assert not np.array_equal(haps(other), haps(r))
    assert np.isfinite(r.values.get("y")).all()


def test_redraw_founders_matches_the_spec_with_founder_draw():
    pop = small_population(generations=2, seed=6, traits=simple_arch(), demes=1, n=100)
    pop.add_trait("z", psg.Additive(var=0.3, n_causal=40), psg.Noise(var=0.7), draw_key=3)
    r = pop.redraw_founders(4)
    spec = r.spec()
    assert spec["founder_draw"] == 4
    rebuilt = psg.Population.from_spec(spec)
    from helpers.populations import same_population
    same_population(r, rebuilt)
    assert r.added_traits == pop.added_traits


def test_redraw_founders_with_assortment_holds_the_pedigree_but_has_no_spec():
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.4))
    pop = small_population(generations=2, seed=8, traits=simple_arch(), demes=1, n=100,
                           mating=mating)
    r = pop.redraw_founders(1)
    np.testing.assert_array_equal(r.individuals.mother, pop.individuals.mother)
    np.testing.assert_array_equal(r.individuals.father, pop.individuals.father)
    with pytest.raises(SpecError, match="mating reads trait values"):
        r.spec()


def test_redraw_founders_needs_the_records_and_a_generator():
    pop = small_population(generations=3, seed=2, demes=1, n=60, linked=False)   # dense, keep 2
    with pytest.raises(SpecError, match="keep_genotypes"):
        pop.redraw_founders(1)
    with pytest.raises(ValueError, match="key"):
        pop.redraw_founders(-1)
    f = psg.founders.Independent(n=30).generate(psg.GenomeMap.uniform(50), np.random.default_rng(0))
    given = psg.Population(genome=psg.GenomeMap.uniform(50), founders=f, seed=1)
    with pytest.raises(SpecError, match="FounderSpec"):
        given.redraw_founders(1)


def test_redraw_founders_survives_save_and_load(tmp_path):
    pop = small_population(generations=2, seed=2, traits=simple_arch(), demes=1, n=80)
    r = pop.redraw_founders(5)
    r.save(tmp_path / "r")
    back = psg.Population.load(tmp_path / "r")
    assert back.spec() == r.spec() and back.spec()["founder_draw"] == 5


# -- designed pedigrees ------------------------------------------------------------------------

SIBMATING = {
    "schema": "psgs.pedigree/1",
    "individuals": [
        {"id": "A", "generation": 0}, {"id": "B", "generation": 0},
        {"id": "C", "generation": 1, "mother": "A", "father": "B"},
        {"id": "D", "generation": 1, "mother": "A", "father": "B"},
        {"id": "H", "generation": 2},                                  # a married-in founder
        {"id": "E", "generation": 2, "mother": "C", "father": "D"},
        {"id": "K", "generation": 3, "mother": "E", "father": "H"},
    ],
    "matings": [["C", "H"]],
}


def test_read_pedigree_orders_sexes_generations_and_matings():
    ped = read_pedigree(SIBMATING)
    assert ped.ids == ("A", "B", "H", "C", "D", "E", "K")             # founders first
    assert ped.n_founders == 3 and ped.n_generations == 4
    assert list(ped.generation) == [0, 0, 0, 1, 1, 2, 3]
    i = ped.index
    assert ped.sex[i("A")] == 0 and ped.sex[i("B")] == 1               # mother, father
    assert ped.sex[i("C")] == 0 and ped.sex[i("D")] == 1               # C mates D to make E
    assert ped.mother[i("E")] == i("C") and ped.father[i("E")] == i("D")
    assert ped.mother[i("A")] == -1
    assert ped.matings.tolist() == [[i("C"), i("H")]]
    assert read_pedigree(ped.to_dict()).ids == ped.ids


@pytest.mark.parametrize("edit, msg", [
    (lambda s: s["individuals"].append({"id": "A", "generation": 0}), "duplicate"),
    (lambda s: s["individuals"][2].pop("father"), "both parents or neither"),
    (lambda s: s["individuals"][2].update(mother="Z"), "not listed"),
    (lambda s: s["individuals"][2].update(generation=0), "earlier generation"),
    (lambda s: s["individuals"][0].update(sex="M"), "sex"),
    (lambda s: s["matings"].append(["A", "A"]), "itself"),
    (lambda s: s["matings"].append(["A", "C"]), "not|same sex|other"),
    (lambda s: s.update(schema="psgs.pedigree/2"), "schema"),
])
def test_read_pedigree_errors(edit, msg):
    s = copy.deepcopy(SIBMATING)
    edit(s)
    with pytest.raises(SpecError, match=msg):
        read_pedigree(s)


def designed(sites=400, n_children=1, linked=False, seed=1, **options):
    spec = copy.deepcopy(SIBMATING)
    ids = [r["id"] for r in spec["individuals"]]
    spec["individuals"] += [{"id": f"K{i}", "generation": 3, "mother": "E", "father": "H"}
                            for i in range(1, n_children)]
    del ids
    ped = read_pedigree(spec)
    genome = psg.GenomeMap.unlinked_sites(sites) if not linked else psg.GenomeMap.uniform(sites)
    founders = psg.founders.Independent(n=ped.n_founders, afs=np.full(sites, 0.5))
    return psg.Population.from_pedigree(spec, genome, founders, seed=seed, **options), ped


def test_from_pedigree_builds_exactly_the_pedigree():
    for linked in (False, True):
        pop, ped = designed(sites=120, n_children=6, linked=linked, traits=simple_arch(n_causal=40),
                            keep_genotypes="all")
        ind = pop.individuals
        assert pop.n_generations == 4 and ind.n == ped.n
        np.testing.assert_array_equal(ind.mother, ped.mother)
        np.testing.assert_array_equal(ind.father, ped.father)
        np.testing.assert_array_equal(ind.sex, ped.sex)
        np.testing.assert_array_equal(ind.generation, ped.generation)
        pop.unions.validate(ind)
        # the genome follows the records: a child's haplotypes are mosaics of the parents'
        h = pop.genome.haplotypes(np.arange(ind.n))
        e, k, c, d = (ped.index(x) for x in "EKCD")
        s = pop.genome.transmission(3).strand(120) if not linked else None
        if s is not None:                    # gamete 0 of the only child is maternal (from E)
            want = np.where(s[0] == 0, h[e, 0], h[e, 1])
            np.testing.assert_array_equal(h[k, 0], want)
        assert pop.unions.n == 4         # A-B, C-D, E-H and the childless C-H
        assert np.isfinite(pop.values.get("y")).all()
        pop.run(1)                           # random mating continues from the last generation
        assert pop.n_generations == 5
    ped_obj = pop.pedigree
    assert ped_obj.mother[ped.index("E")] == ped.index("C")


def test_designed_population_is_reproducible_from_its_spec_and_study_schema():
    pop, ped = designed(sites=80, n_children=6, traits=simple_arch(n_causal=30), keep_genotypes="all")
    pop.run(1)
    spec = pop.spec()
    assert spec["pedigree"] == ped.to_dict()
    rebuilt = psg.Population.from_spec(spec)
    from helpers.populations import same_population
    same_population(pop, rebuilt)
    sheet = {"population": {k: v for k, v in spec.items()}}
    c = complete(sheet)
    assert c["population"]["pedigree"] == ped.to_dict() and complete(c) == c
    assert PopulationSpec.from_dict(c["population"]).n_generations == 5
    bad = copy.deepcopy(c)
    bad["population"]["pedigree"]["individuals"][2]["mother"] = "nobody"
    with pytest.raises(SpecError, match="not listed"):
        complete(bad)


def test_from_pedigree_founder_count_must_match():
    f = psg.founders.Independent(n=10)
    with pytest.raises(ValueError, match="founders"):
        psg.Population.from_pedigree(SIBMATING, psg.GenomeMap.unlinked_sites(20), f, seed=1)


# -- R19: segregation variance from an inbred parent --------------------------------------------

def _resid_sq(pop, ped):
    """Squared allele segregation residual of K's maternal gamete: ``(x_m - (x_E)/2)^2``."""
    h = pop.genome.haplotypes(np.arange(pop.individuals.n)).astype(float)
    e, k = ped.index("E"), ped.index("K")
    return (h[k, 0] - 0.5 * (h[e, 0] + h[e, 1])) ** 2


def test_r19_unconditional_segregation_variance_of_an_inbred_parent():
    """E has inbreeding 1/4 (full-sib parents): Var = p q (1 - f) / 2 = 0.09375 at p = 1/2
    (0.125 for an outbred parent), averaged over transmissions and founder alleles."""
    sites, n_children = 4000, 6
    pop, ped = designed(sites=sites, n_children=n_children, keep_genotypes="all", seed=11)
    f_ped = pop.pedigree.inbreeding([ped.index("E"), ped.index("C"), ped.index("H")])
    np.testing.assert_allclose(f_ped, [0.25, 0.0, 0.0])
    h = pop.genome.haplotypes(np.arange(pop.individuals.n)).astype(float)
    e = ped.index("E")
    kids = np.flatnonzero(pop.individuals.mother == e)
    assert kids.size == n_children
    r2 = ((h[kids, 0, :] - 0.5 * (h[e, 0] + h[e, 1])) ** 2).mean()
    want = 0.5 * 0.25 * (1 - f_ped[0])
    assert r2 == pytest.approx(want, rel=0.03)
    # an outbred parent (C: children of unrelated-by-pedigree founders) gives 0.125
    c = ped.index("C")
    # C's own gametes are not observed in this pedigree, but E's paternal side is D's: use
    # E's residual from D (father, f = 0): E's paternal gamete is h[e, 1]
    r2_d = ((h[e, 1] - 0.5 * (h[ped.index("D"), 0] + h[ped.index("D"), 1])) ** 2).mean()
    assert r2_d == pytest.approx(0.125, rel=0.08) and c >= 0


def test_r19_conditional_on_transmissions_by_redrawing_founders():
    """With every transmission fixed and founder alleles redrawn, the mean squared residual of
    an inbred parent's gamete is p q (1 - f_hat) / 2, f_hat the realized fraction of sites at
    which the parent's two alleles descend from one founder allele (the document's hat f)."""
    sites, n_keys = 1500, 40
    pop, ped = designed(sites=sites, keep_genotypes="all", seed=5,
                        storage_options={"track_origin": True})
    e, k = ped.index("E"), ped.index("K")
    origin = pop.genome.origin(np.array([e]))[0]
    f_hat = float((origin[0] == origin[1]).mean())
    assert 0.15 < f_hat < 0.35                      # near the pedigree value 1/4
    acc = []
    for key in range(n_keys):
        r = pop.redraw_founders(key)
        np.testing.assert_array_equal(r.genome.origin(np.array([e])), origin[None])
        acc.append(_resid_sq(r, ped))
    got = float(np.mean(acc))
    assert got == pytest.approx(0.5 * 0.25 * (1 - f_hat), rel=0.04)
    # fixed transmissions: at an identical-by-descent site the residual is zero for every draw
    ibd = origin[0] == origin[1]
    assert np.all(np.array(acc)[:, ibd] == 0)


# -- copies and role ---------------------------------------------------------------------------

def _copies(n, sites=60, children=1, **options):
    spec = {**copy.deepcopy(SIBMATING), "copies": n}
    spec["individuals"] += [{"id": f"K{i}", "generation": 3, "mother": "E", "father": "H"}
                            for i in range(1, children)]
    ped = read_pedigree(spec)
    founders = psg.founders.Independent(n=ped.n_founders, afs=np.full(sites, 0.5))
    pop = psg.Population.from_pedigree(spec, psg.GenomeMap.unlinked_sites(sites), founders, seed=2,
                                       **options)
    return pop, ped


def test_copies_make_disjoint_families_with_the_same_roles():
    one = read_pedigree(SIBMATING)
    assert one.copies == 1 and one.to_dict()["copies"] == 1 and one.ids == tuple(one.role_ids[r] for r in one.role)
    pop, ped = _copies(3, traits=simple_arch(n_causal=20), keep_genotypes="all")
    ind = pop.individuals
    assert ped.copies == 3 and ped.n == 3 * one.n and ped.n_founders == 3 * one.n_founders
    assert pop.n_generations == one.n_generations and ind.n == ped.n
    np.testing.assert_array_equal(ind.attrs["role"], ped.role)
    for c in range(3):                              # every copy has each role once
        assert sorted(ped.role[ped.family == c]) == sorted(one.role)
    # disjoint: a person's parents are in the same family, and carry the parents' roles
    for i in np.flatnonzero(ped.mother >= 0):
        m, f = ped.mother[i], ped.father[i]
        assert ped.family[m] == ped.family[f] == ped.family[i]
        r = ped.role_ids[ped.role[i]]
        base = one.index(r)
        assert ped.role_ids[ped.role[m]] == one.role_ids[one.role[one.mother[base]]]
    pop.unions.validate(ind)
    assert pop.unions.n == 3 * 4
    assert ped.index("E", 2) != ped.index("E", 0)
    assert np.isfinite(pop.values.get("y")).all()
    big, bped = _copies(2, sites=30, children=6, keep_genotypes="all")
    big.run(1)                                      # later generations are not in the design
    assert (np.asarray(big.individuals.attrs["role"])[bped.n:] == -1).all()


def test_copies_one_equals_no_copies_and_survives_the_spec():
    a, _ = _copies(1, keep_genotypes="all")
    b, bped = designed(sites=60, keep_genotypes="all")
    spec = copy.deepcopy(SIBMATING)
    assert read_pedigree(spec).to_dict()["copies"] == 1
    assert a.individuals.n == b.individuals.n == bped.n
    np.testing.assert_array_equal(a.individuals.mother, b.individuals.mother)
    sheet = complete({"population": a.spec()})
    assert sheet["population"]["pedigree"]["copies"] == 1
    for bad in (0, -1, 2.5, True, "2"):
        with pytest.raises(SpecError, match="copies"):
            read_pedigree({**spec, "copies": bad})
    pop, ped = _copies(2, sites=30, keep_genotypes="all")
    assert pop.spec()["pedigree"]["copies"] == 2
    from helpers.populations import same_population
    same_population(pop, psg.Population.from_spec(pop.spec()))
    r = pop.redraw_founders(0)
    np.testing.assert_array_equal(r.individuals.attrs["role"], ped.role)


def test_statistics_by_role_and_where_role():
    from popstatgensim import quantities as Q
    pop, ped = _copies(5, sites=200, keep_genotypes="all")
    cohort = pop.cohort(generations=[0, 1, 2, 3])
    by = Q.measure(pop, "count(1; by=role)", cohort)
    labels = [l[0] if isinstance(l, (list, tuple)) else l for l in by.index["labels"]]
    assert sorted(labels) == sorted(ped.role_ids) and set(by.value) == {5.0}
    # where=role == E picks the person in every copy (E is also the name of a design id, not a
    # component of any trait here)
    only = Q.measure(pop, "count(1; where=role == E)", cohort)
    assert only.value == 5
    # the id may be quoted, as the labels of by=role are strings: one canonical request text
    quoted = Q.measure(pop, "count(1; where=role == 'E')", cohort)
    assert quoted.value == 5 and quoted.quantity == only.quantity and quoted.id == only.id
    assert Q.measure(pop, 'count(1; where=role != "E")', cohort).value == by.value[0] * (len(labels) - 1)
    assert Q.measure(pop, "count(1; where=role == E)", cohort).n_units == 5
    # f_hat of the inbred person E is 1/4 in every copy; of the others 0
    f_e = Q.measure(pop, "mean(f_hat; where=role == E)", cohort)
    assert f_e.value == pytest.approx(0.25)
    f_k = Q.measure(pop, "mean(f_hat; where=role == K)", cohort)
    assert f_k.value == pytest.approx(0.0)
    with pytest.raises(ValueError, match="not a person"):
        Q.measure(pop, "count(1; where=role == Z)", cohort)
