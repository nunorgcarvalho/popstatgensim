"""The Population orchestrator: construction, the run loop, structure changes, add_trait, spec."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from helpers.populations import rich_arch, same_population, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.core.errors import MissingDataError, SpecError


# -- construction ---------------------------------------------------------------------------------

def test_construction_makes_generation_zero_with_traits():
    pop = small_population(traits=rich_arch())
    assert pop.n_generations == 1 and pop.generation == 0 and pop.n_latest == 400 and pop.n == 400
    ind = pop.individuals
    assert ind.n == 400 and (ind.mother == -1).all() and (ind.union == -1).all()
    np.testing.assert_array_equal(ind.deme, pop.founders.deme)
    assert pop.genome.n_individuals == 400
    for t in ("edu", "income"):
        assert np.isfinite(pop.values.get(t)).all()
    # founders get 0 for components that need parents, recorded by the engine
    assert (pop.values.get("edu", "parental_genetic") == 0).all() and (pop.values.get("edu", "transmission") == 0).all()
    assert pop.log[0]["traits"]["no_parents"]["edu.parental_genetic"] == 400
    assert pop.log[0]["founders"]["deme_sizes"] == [200, 200]
    assert set(pop.log[0]["timing"]) == {"founders", "realize", "traits"}
    assert "Population(" in repr(pop)


def test_founder_sex_is_exactly_half_male_per_deme():
    pop = small_population(n=101, demes=3)
    sex, deme = pop.individuals.sex, pop.individuals.deme
    for k in range(3):
        m = int(sex[deme == k].sum())
        assert m in (50, 51)


def test_storage_defaults_and_validation():
    assert small_population().storage == "mosaic"
    assert small_population(linked=False, demes=1).storage == "dense"
    assert type(small_population(storage="dense").genome).__name__ == "DenseStore"
    with pytest.raises(ValueError, match="storage"):
        small_population(storage="sparse")
    with pytest.raises(TypeError, match="GenomeMap"):
        psg.Population(genome="map", founders=psg.founders.Independent(n=10))
    with pytest.raises(ValueError, match="sites"):
        f = psg.founders.Independent(n=10).generate(psg.GenomeMap.uniform(50), np.random.default_rng(0))
        psg.Population(genome=psg.GenomeMap.uniform(60), founders=f)


def test_specs_may_be_given_as_dicts():
    arch = simple_arch()
    a = psg.Population(genome=psg.GenomeMap.uniform(300), founders=psg.founders.Independent(n=100),
                       traits=arch, mating=psg.Mating(), seed=3).run(2)
    b = psg.Population(genome=psg.GenomeMap.uniform(300), founders={"kind": "independent", "n": 100},
                       traits=arch.to_dict(), mating={}, seed=3).run(2)
    same_population(a, b)


# -- running --------------------------------------------------------------------------------------

def test_run_appends_aligned_generations():
    pop = small_population(traits=rich_arch(), generations=3)
    ind, store = pop.individuals, pop.genome
    assert pop.n_generations == 4 and ind.n == 1600
    assert [store.generation_slices[g] for g in range(4)] == [ind.generation_slice(g) for g in range(4)]
    sm, sf = store.parents(np.arange(ind.n))
    np.testing.assert_array_equal(sm, ind.mother)
    np.testing.assert_array_equal(sf, ind.father)
    pop.unions.validate(ind)
    for t in ("edu", "income"):
        assert np.isfinite(pop.values.get(t)).all()
    # no migration: children are born where their parents mated, which is where they were born
    later = ind.generation > 0
    np.testing.assert_array_equal(ind.deme[later], ind.deme[ind.mother[later]])
    assert pop.run(0) is pop and pop.n_generations == 4


def test_same_seed_same_population_and_different_seed_differs():
    a = small_population(traits=rich_arch(), seed=7, generations=2)
    b = small_population(traits=rich_arch(), seed=7, generations=2)
    same_population(a, b)
    c = small_population(traits=rich_arch(), seed=8, generations=2)
    assert not np.array_equal(a.individuals.mother, c.individuals.mother)


def test_trait_model_does_not_change_genomes_or_pedigree():
    """Streams are named: with mating that does not read traits, the traits change nothing else."""
    a = small_population(traits=simple_arch(), seed=4, generations=3)
    b = small_population(traits=rich_arch(), seed=4, generations=3)
    for col in ("sex", "mother", "father", "union", "deme"):
        np.testing.assert_array_equal(getattr(a.individuals, col), getattr(b.individuals, col))
    rows = a.individuals.generation_slice(-1)
    np.testing.assert_array_equal(a.genome.haplotypes(rows), b.genome.haplotypes(rows))
    np.testing.assert_array_equal(a.founders.freq, b.founders.freq)


def test_log_records_each_generation():
    seen = []

    def mean_y(pop, g):
        seen.append(g)
        return float(pop.values.get("y", individuals=pop.individuals.generation_slice(g)).mean())

    pop = small_population(traits=simple_arch(), structure=psg.Structure.islands(2, n=200, m=0.1))
    pop.run(2, recorders=mean_y)
    pop.run(1, recorders={"n": lambda p, g: p.n_latest})
    assert seen == [1, 2]
    assert len(pop.log) == 4 and [e["generation"] for e in pop.log] == [0, 1, 2, 3]
    e = pop.log[1]
    assert e["n"] == 400 and e["structure"] == {"n_demes": 2, "n": 400}
    assert {"mating", "meiosis", "tables", "traits", "recorders"} <= set(e["timing"])
    assert e["mating"]["n_offspring"] == 400 and e["traits"]["generation"] == 1
    mig = e["migration"]
    assert sum(mig["emigrants"]) == sum(mig["immigrants"]) == mig["n_migrants"] > 0
    assert sum(mig["adults_by_mating_deme"]) == 400
    assert isinstance(e["recorders"]["mean_y"], float) and pop.log[3]["recorders"] == {"n": 400}
    json.dumps(pop.log)  # plain JSON
    with pytest.raises(TypeError, match="callable"):
        pop.run(1, recorders={"bad": 3})


def test_stage_hook_sees_every_stage():
    pop = small_population(traits=simple_arch())
    stages = []
    pop._stage_hook = lambda stage, g, seconds: stages.append((stage, g)) or seconds >= 0
    pop.run(1)
    assert stages == [("mating", 1), ("meiosis", 1), ("tables", 1), ("traits", 1)]


def test_assortment_reads_current_trait_values():
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.9))
    pop = small_population(n=400, demes=1, traits=simple_arch(var_a=0.8, var_e=0.2), mating=mating)
    pop.run(1)
    y = pop.values.get("y")
    r = np.corrcoef(y[pop.unions.mother], y[pop.unions.father])[0, 1]
    assert r > 0.75


def test_pedigree_is_lazy_and_rebuilt():
    pop = small_population(generations=1)
    p1 = pop.pedigree
    assert pop.pedigree is p1 and p1.n == 800
    pop.run(1)
    assert pop.pedigree is not p1 and pop.pedigree.n == 1200


def test_avoid_relatives_runs_through_the_population():
    mating = psg.Mating(avoid_relatives=1)
    pop = small_population(n=60, demes=1, mating=mating, generations=3)
    ped = pop.pedigree
    k = ped.kinship(pop.unions.mother, pop.unions.father,
                    base_generation=None)
    gens = pop.unions.generation
    assert (k[gens >= 3] < 0.25 - 1e-9).all()


# -- structure ------------------------------------------------------------------------------------

def test_structured_founders_without_a_structure_keep_their_demes():
    pop = small_population(n=60, demes=3, structure=None)
    S = pop.structure
    assert S is not None and S.sizes == (60, 60, 60) and S.migration is None
    assert S.names == ("deme0", "deme1", "deme2") and S.coords is None
    assert pop.log[0]["inferred_structure"] == S.to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pop.run(2)
    ind = pop.individuals
    later = ind.generation > 0
    np.testing.assert_array_equal(ind.deme[later], ind.deme[ind.mother[later]])   # no migration
    assert np.bincount(ind.deme[ind.generation_slice(-1)]).tolist() == [60, 60, 60]
    assert pop.spec()["structure"] is None                                      # inferred again
    assert small_population(demes=1, structure=None).structure is None
    assert small_population(structure=None).log[0]["inferred_structure"]["names"] == ["deme0", "deme1"]
    # pooling stays possible, explicitly
    pop.run(1, structure=psg.Structure.panmictic(180), deme_map=0)
    assert (ind.deme[ind.generation_slice(-1)] == 0).all()
    with pytest.raises(ValueError, match="keep their demes"):
        psg.Population(genome=psg.GenomeMap.uniform(100), deme_map=[0, 0],
                       founders=psg.founders.Structured.islands(2, n=10, fst=0.1))


def test_inferred_structure_carries_grid_coordinates_and_admixed_demes():
    genome = psg.GenomeMap.uniform(200)
    grid = psg.Population(genome=genome, seed=1,
                          founders=psg.founders.Structured.grid(2, 3, n=10, fst_by_level=[0.02, 0.01]))
    S = grid.structure
    ref = psg.Structure.grid(2, 3, n=10, m=0.0)
    assert S.names == ref.names and S.sizes == ref.sizes
    np.testing.assert_array_equal(S.coords, ref.coords)
    np.testing.assert_array_equal(grid.coords(0), ref.coords)
    grid.run(1)
    np.testing.assert_array_equal(grid.coords(1), ref.coords)
    adm = psg.Population(genome=genome, seed=1, founders=psg.founders.Structured.islands(
        2, n=20, fst=0.1, admixture=("dirichlet", 1.0), n_admixed=12)).run(1)
    assert adm.structure.names == ("deme0", "deme1", "admixed")
    assert adm.structure.sizes == (20, 20, 12)
    assert np.bincount(adm.individuals.deme[adm.individuals.generation_slice(1)]).tolist() == [20, 20, 12]


def test_deme_names_must_agree_unless_mapped():
    founders = psg.founders.Structured.grid(2, 2, n=20, fst_by_level=[0.02])
    genome = psg.GenomeMap.uniform(200)
    psg.Population(genome=genome, founders=founders, structure=psg.Structure.grid(2, 2, n=20, m=0.1))
    with pytest.raises(ValueError, match=r"(?s)x0y0, x1y0.*deme0, deme1, deme2, deme3"):
        psg.Population(genome=genome, founders=founders, structure=psg.Structure.islands(4, n=20, m=0.1))
    pop = psg.Population(genome=genome, founders=founders, structure=psg.Structure.islands(4, n=20, m=0.1),
                         deme_map=[0, 1, 2, 3], seed=1).run(1)
    assert pop.log[1]["deme_map"] == [0, 1, 2, 3]
    unnamed = psg.Structure(sizes=(20, 20, 20, 20))                 # carries no names: by index
    pop.run(1, structure=unnamed)
    pop.run(1, structure=psg.Structure.grid(2, 2, n=20, m=0.0))     # previous had no names either
    with pytest.raises(ValueError, match="name their 4 demes, differently"):
        pop.run(1, structure=psg.Structure.islands(4, n=20, m=0.0))
    pop.run(1, structure=psg.Structure.islands(4, n=20, m=0.0), deme_map=list(range(4)))


def test_founder_and_structure_demes_must_line_up():
    with pytest.raises(ValueError, match="3 demes .* structure has 2.*deme_map"):
        small_population(demes=3, structure=psg.Structure.islands(2, n=100, m=0.0))
    with pytest.raises(ValueError, match="1 demes .* structure has 4"):
        small_population(demes=1, structure=psg.Structure.islands(4, n=50, m=0.1))
    with pytest.raises(ValueError, match="no structure|there is none"):
        psg.Population(genome=psg.GenomeMap.uniform(100), founders=psg.founders.Independent(n=20),
                       deme_map=[0])


def test_admixed_founders_need_a_deme_map_and_inherit_ancestry():
    genome = psg.GenomeMap.uniform(400, n_chrom=2, morgans=2.0)
    founders = psg.founders.Structured.islands(2, n=100, fst=0.1, admixture=("dirichlet", 1.0),
                                               n_admixed=60)
    S = psg.Structure.islands(2, n=130, m=0.05)
    with pytest.raises(ValueError, match=r"deme0, deme1, admixed"):
        psg.Population(genome=genome, founders=founders, structure=S)
    pop = psg.Population(genome=genome, founders=founders, structure=S, deme_map=[0, 1, 0],
                         seed=2).run(2)
    ind = pop.individuals
    assert pop.log[1]["deme_map"] == [0, 1, 0] and pop.log[2]["deme_map"] is None
    for name in ("ancestry_deme0", "ancestry_deme1"):
        a = np.asarray(ind.attrs[name])
        later = ind.generation > 0
        np.testing.assert_allclose(a[later], 0.5 * (a[ind.mother[later]] + a[ind.father[later]]))
    tot = np.asarray(ind.attrs["ancestry_deme0"]) + np.asarray(ind.attrs["ancestry_deme1"])
    np.testing.assert_allclose(tot, 1.0)


def test_structure_change_merge_split_and_rules():
    pop = small_population(n=100, demes=4, structure=psg.Structure.islands(4, n=100, m=0.0),
                           generations=1)
    # different number of demes without a map
    with pytest.raises(ValueError, match="4 demes but the structure has 2"):
        pop.run(1, structure=psg.Structure.islands(2, n=200, m=0.0))
    assert pop.n_generations == 2                  # nothing happened
    # merge 0,1 -> 0 and 2,3 -> 1
    pop.run(1, structure=psg.Structure.islands(2, n=200, m=0.0), deme_map=[0, 0, 1, 1])
    ind = pop.individuals
    rows = ind.generation_slice(-1)
    old = ind.deme[ind.mother[rows]]
    np.testing.assert_array_equal(ind.deme[rows], np.array([0, 0, 1, 1])[old])
    assert pop.structure.n_demes == 2
    pop.run(1)                                     # the new structure stays in force
    assert np.bincount(ind.deme[ind.generation_slice(-1)]).tolist() == [200, 200]
    # split each deme in two at random
    P = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])
    pop.run(1, structure=psg.Structure.islands(4, n=100, m=0.0), deme_map=P)
    rows = ind.generation_slice(-1)
    par_deme = ind.deme[ind.mother[rows]]
    assert set(zip(par_deme.tolist(), ind.deme[rows].tolist())) <= {(0, 0), (0, 1), (1, 2), (1, 3)}
    assert np.bincount(ind.deme[rows]).tolist() == [100] * 4
    n_gen = pop.n_generations
    for bad in ([0, 1], [[0.5, 0.5]], [0, 5, 0, 0], 1.5, [[0.5, 0.6]] * 4):
        with pytest.raises(ValueError):
            pop.run(1, structure=psg.Structure.islands(2, n=10, m=0.0), deme_map=bad)
    assert pop.n_generations == n_gen
    # everyone into one deme, then panmixia
    pop.run(1, structure=psg.Structure.panmictic(300), deme_map=0)
    assert pop.n_latest == 300 and (ind.deme[ind.generation_slice(-1)] == 0).all()


def test_deme_map_for_a_zero_generation_run_waits():
    pop = small_population(n=50, demes=2)
    pop.run(0, structure=psg.Structure.panmictic(100), deme_map=0)
    pop.run(1)
    assert pop.log[1]["deme_map"] == 0


def test_mating_change_between_runs():
    pop = small_population(n=200, demes=1, traits=simple_arch(var_a=0.9, var_e=0.1), generations=1)
    pop.run(1, mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.95)))
    y = pop.values.get("y")
    u = pop.unions.generation == 2
    assert np.corrcoef(y[pop.unions.mother[u]], y[pop.unions.father[u]])[0, 1] > 0.8
    assert pop.mating.assortment is not None
    pop.run(1)                                     # still assortative
    u = pop.unions.generation == 3
    assert np.corrcoef(y[pop.unions.mother[u]], y[pop.unions.father[u]])[0, 1] > 0.8


def test_coordinates_follow_the_structure_in_force():
    arch = psg.Architecture()
    arch.trait("y", psg.Field(var=1.0, scale=1.0), psg.Noise(var=0.1))
    genome = psg.GenomeMap.uniform(200)
    founders = psg.founders.Structured.grid(2, 2, n=40, fst_by_level=[0.02])
    pop = psg.Population(genome=genome, founders=founders, traits=arch,
                         structure=psg.Structure.grid(2, 2, n=40, m=0.0), seed=1).run(1)
    ind = pop.individuals
    np.testing.assert_array_equal(pop.coords(0), psg.Structure.grid(2, 2, n=40, m=0.0).coords)
    rows = ind.generation_slice(1)
    xy = np.column_stack([ind.attrs["x"][rows], ind.attrs["y"][rows]])
    np.testing.assert_array_equal(xy, pop.coords(1)[ind.deme[rows]])
    F = pop.values.get("y", "field")
    # the field is a function of the deme's position: one value per deme in each generation
    for g in (0, 1):
        r = ind.generation_slice(g)
        for k in range(4):
            assert np.unique(F[r][ind.deme[r] == k]).size == 1
    # a new structure with other coordinates: the same field read at the new positions
    moved = psg.Structure(sizes=(40, 40, 40, 40), coords=np.array([[0, 0], [1, 0], [5, 5], [6, 5]]))
    pop.run(1, structure=moved)
    F = pop.values.get("y", "field")
    r1, r2 = ind.generation_slice(1), ind.generation_slice(2)
    f1 = {k: F[r1][ind.deme[r1] == k][0] for k in range(4)}
    f2 = {k: F[r2][ind.deme[r2] == k][0] for k in range(4)}
    assert f2[0] == f1[0] and f2[1] == f1[1] and f2[2] != f1[2] and f2[3] != f1[3]


# -- add_trait ------------------------------------------------------------------------------------

def test_add_trait_equals_declaring_it_at_construction():
    def arch(both):
        a = psg.Architecture()
        a.trait("y", psg.Additive(var=0.5, n_causal=100), psg.Noise(var=0.5))
        if both:
            a.trait("z", psg.Additive(var=0.3, n_causal=80), psg.ParentalGenetic(var=0.1, n_causal=80),
                    psg.Causal(source="y", coef=0.2), psg.Group(by="deme", var=0.1),
                    psg.Group(by="sibship", var=0.1), psg.Noise(var=0.5))
            a.correlate("z.additive", "z.parental_genetic", r=0.4)
        return a
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.4))
    a = small_population(traits=arch(True), mating=mating, generations=3)
    b = small_population(traits=arch(False), mating=mating, generations=3)
    z = arch(True)["z"]
    b.add_trait("z", *z.components, correlate=[("z.additive", "z.parental_genetic", 0.4)])
    same_population(a, b, genotypes=False)
    assert b.log[-1]["added_traits"]["z"] == {"evaluated": [0, 1, 2, 3], "skipped": []}
    for g in range(4):
        assert b.architecture.diagnostics[g]["no_parents"] == a.architecture.diagnostics[g]["no_parents"]
    for lab in ("z.additive", "z.parental_genetic"):
        np.testing.assert_array_equal(a.architecture.effects(lab)[1], b.architecture.effects(lab)[1])


def test_add_trait_skips_generations_without_genotypes_and_rejects_bad_correlations(caplog):
    pop = small_population(linked=False, demes=1, traits=simple_arch(), generations=3)
    with caplog.at_level("WARNING", logger="popstatgensim.simulation.population"):
        pop.add_trait("p", psg.ParentalGenetic(var=0.2, n_causal=50), psg.Noise(var=0.5))
    assert "stay undefined" in caplog.text
    info = pop.log[-1]["added_traits"]["p"]
    assert info == {"evaluated": [3], "skipped": [0, 1, 2]}   # dense store keeps 2 generations
    v = pop.values.get("p")
    assert np.isnan(v[pop.individuals.generation_slice(2)]).all()
    assert np.isfinite(v[pop.individuals.generation_slice(3)]).all()
    with pytest.raises(ValueError, match="existing trait"):
        pop.add_trait("q", psg.Additive(var=0.1, n_causal=10), correlate=[("q.additive", "y.additive", 0.5)])
    with pytest.raises(ValueError, match="already exists"):
        pop.add_trait("y", psg.Noise(var=1.0))


def test_traits_can_be_added_to_a_population_without_any():
    pop = small_population(generations=2)
    assert pop.architecture.spec.traits == ()
    with pytest.raises(MissingDataError):
        pop.truth()
    pop.add_trait("y", psg.Additive(var=0.5, n_causal=50), psg.Noise(var=0.5))
    assert np.isfinite(pop.values.get("y")).all()
    assert 0 < pop.truth().h2["y"] < 1


# -- cohorts and truth ----------------------------------------------------------------------------

def test_cohort_constructors():
    pop = small_population(generations=2)
    assert pop.cohort().n == 400 and pop.cohort().generations == [2]
    assert pop.cohort(generation=0).generations == [0]
    c = pop.cohort(generations=[-2, -1])
    assert c.n == 800 and c.generations == [1, 2]
    assert pop.cohort(generations=1).generations == [1]
    np.testing.assert_array_equal(pop.cohort(idx=[5, 3]).idx, [5, 3])
    with pytest.raises(ValueError, match="one of"):
        pop.cohort(generation=1, idx=[1])
    with pytest.raises(ValueError, match="twice"):
        pop.cohort(generations=[2, -1])
    with pytest.raises(IndexError):
        pop.cohort(generation=5)


def test_truth_defaults_to_the_latest_generation():
    pop = small_population(traits=rich_arch(), generations=2)
    t = pop.truth()
    assert t.n == 400 and t.generations == [2]
    t2 = pop.truth(np.arange(400), trait="edu", relatives=["full_siblings"])
    assert t2.generations == [0] and "full_siblings" in t2.relatives


# -- specification --------------------------------------------------------------------------------

def test_spec_round_trip_through_json_reproduces_the_population():
    genome = psg.GenomeMap.uniform(500, n_chrom=2, morgans=2.0)
    founders = psg.founders.Structured.islands(2, n=150, fst=0.05, admixture=("dirichlet", 1.0),
                                               n_admixed=40)
    pop = psg.Population(genome=genome, founders=founders, traits=rich_arch(),
                         mating=psg.Mating(assortment=psg.Assortment(on="edu", r=0.3)),
                         structure=psg.Structure.islands(2, n=170, m=0.02), deme_map=[0, 1, 1],
                         seed=11)
    pop.run(2)
    pop.add_trait("h", psg.Additive(var=0.5, n_causal=40), psg.Noise(var=0.5))
    pop.run(1, structure=psg.Structure.islands(3, n=120, m=0.01),
            deme_map=np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]),
            mating=psg.Mating(partners=psg.Partners(q=(1.0, 0.2))))
    spec = json.loads(json.dumps(pop.spec()))
    assert spec["seed"] == {"project": None, "replicate": None, "value": 11} and spec["schema"] == "psgs.population/1"
    assert [ph["generations"] for ph in spec["schedule"]] == [2, 1]
    assert [a["trait"]["name"] for a in spec["added_traits"]] == ["h"]
    assert spec["added_traits"][0]["after"] == 1          # added between the two runs
    assert "history" not in spec and "popstatgensim" not in spec
    again = psg.Population.from_spec(spec)
    same_population(pop, again)
    assert again.spec() == spec


def test_spec_needs_a_founder_spec():
    f = psg.founders.Independent(n=20).generate(psg.GenomeMap.uniform(50), np.random.default_rng(0))
    pop = psg.Population(genome=psg.GenomeMap.uniform(50), founders=f, seed=1)
    assert pop.founder_spec is None
    with pytest.raises(SpecError, match="FromArrays"):
        pop.spec()
    with pytest.raises(SpecError, match="schedule"):
        spec = small_population().spec()
        spec["schedule"] = [{"op": "explode"}]
        psg.Population.from_spec(spec)


# -- genotype retention ---------------------------------------------------------------------------

def test_keep_genotypes_sets_retention_and_errors_name_it(caplog):
    dense = small_population(n=40, demes=1, linked=False, traits=simple_arch(n_causal=20),
                             generations=3)
    assert dense.keep_genotypes is None and dense.genotypes_available() == [2, 3]
    with pytest.raises(MissingDataError, match=r"generation\(s\) \[1\].*keep_genotypes=None.*latest 2"):
        dense.cohort(generation=1).genotypes
    with pytest.raises(MissingDataError, match="keep_genotypes"):
        dense.cohort(generation=0).view(np.arange(5))
    with pytest.raises(MissingDataError, match="keep_genotypes"):
        dense.truth(dense.individuals.generation_slice(1), current_freq=True)
    assert dense.truth(current_freq=True).genic_current is not None
    with caplog.at_level("WARNING"):
        kept, _, _ = dense.cohort(generations=[2, 3]).with_parents()
        dense.add_trait("z", psg.Noise(var=1.0))
    assert kept.generations == [3]
    lines = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("with_parents") and "keep_genotypes" in m for m in lines)
    assert any(m.startswith("add_trait") and "keep_genotypes" in m for m in lines)
    full = small_population(n=40, demes=1, linked=False, keep_genotypes="all", generations=3)
    assert full.genotypes_available() == [0, 1, 2, 3] and full.genome.keep_last is None
    three = small_population(n=40, demes=1, linked=False, keep_genotypes=3, generations=3)
    assert three.genotypes_available() == [1, 2, 3]
    mosaic = small_population(n=40, demes=1, keep_genotypes=2, generations=3)
    assert mosaic.genome.mosaic_cache == 2 and mosaic.genotypes_available() == [0, 1, 2, 3]
    assert small_population(n=40, demes=1, keep_genotypes="all").genome.mosaic_cache == 3
    for bad in (0, -1, "some", 1.5, True):
        with pytest.raises(ValueError, match="keep_genotypes"):
            small_population(n=20, demes=1, keep_genotypes=bad)
    with pytest.raises(ValueError, match="not both"):
        small_population(n=20, demes=1, linked=False, keep_genotypes=2,
                         storage_options={"keep_last": 1})
    spec = three.spec()
    assert spec["keep_genotypes"] == 3
    assert psg.Population.from_spec(spec).genotypes_available() == [1, 2, 3]
