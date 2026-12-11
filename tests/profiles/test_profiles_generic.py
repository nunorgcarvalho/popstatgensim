"""The generic profiles (P3): random_mating, demes and assortative populations, and the uniform
(plain and matched null), window and generations ascertainment profiles, including the mapping to
falconer's benchmark populations."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import profiles
from popstatgensim.cohort.sampling import SamplingDesign
from popstatgensim.profiles import IncompatibleError, ProfileError

pytestmark = pytest.mark.filterwarnings("ignore")

GENOME = {"kind": "uniform", "n_sites": 100, "n_chrom": 2, "morgans": 2.0}
N = 600


def _gen(pop):
    return np.asarray(pop.individuals.generation)


@pytest.fixture(scope="module")
def rm():
    return profiles.population("random_mating").build(N, seed=3, genome=GENOME)


# -- the package registry -------------------------------------------------------------------------

def test_registry_has_the_generic_profiles_released_and_default():
    reg = profiles.registry()
    assert reg.validate(raise_on_problem=False) == []
    for kind, names in (("population", ("random_mating", "demes", "assortative")),
                        ("ascertainment", ("uniform", "window", "sparse_window",
                                           "sparse_all_ages", "dense", "generations"))):
        for name in names:
            assert reg.default(kind, name) == 1
            assert reg.get(f"{kind}:{name}@1").status == "released"


# -- populations: the falconer benchmark mapping ---------------------------------------------------

def test_random_mating_is_falconers_rm(rm):
    assert rm.n_generations == 6 and set(_gen(rm)) == set(range(6))
    assert (_gen(rm) == 5).sum() == N
    rec = profiles.build_record(rm)
    assert rec["profile"] == "population:random_mating@1"
    spec = profiles.population("random_mating").spec(N, seed=3, genome=GENOME).to_dict()
    assert spec["founders"] == psg.founders.Independent(n=N).to_dict()
    assert spec["mating"] == psg.Mating(offspring=psg.Offspring.poisson()).to_dict()
    assert spec["schedule"] == [{"generations": 5, "mating": None, "structure": None,
                                 "deme_map": None}]


@pytest.mark.parametrize("fst, mig", [(0.005, 0.0), (0.05, 0.0), (0.05, 0.2)])
def test_demes_are_falconers_bn005_bn05_mig05(fst, mig):
    P = profiles.population("demes", fst=fst, migration=mig)
    assert P.modified is False and P.use == {"fst": fst, "migration": mig}
    spec = P.spec(N, seed=1, genome=GENOME).to_dict()
    assert spec["founders"] == psg.founders.Structured.islands(2, n=N // 2, fst=fst).to_dict()
    assert spec["structure"] == psg.Structure.islands(2, n=N // 2, m=mig).to_dict()
    pop = P.build(N, seed=1, genome=GENOME)
    assert set(np.asarray(pop.individuals.deme)) == {0, 1}


@pytest.mark.parametrize("r", [0.3, 0.6])
def test_assortative_is_falconers_am3_am6(r):
    P = profiles.population("assortative", r=r)
    assert P.family.generations == 8
    spec = P.spec(N, seed=1, genome=GENOME).to_dict()
    assert spec["mating"]["assortment"]["r"] == r and spec["mating"]["assortment"]["on"] == "y"
    pop = P.build(N, seed=1, genome=GENOME)
    assert pop.n_generations == 9


def test_assortative_needs_its_trait():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.5, n_causal=20), psg.Noise(var=0.5))
    P = profiles.population("assortative")
    with pytest.raises(ProfileError, match="assortment is on trait 'y'"):
        P.build(N, seed=1, genome=GENOME, traits=arch)
    pop = P.modify(trait="z").build(N, seed=1, genome=GENOME, traits=arch)
    assert pop.n_generations == 9


def test_dense_offspring_and_unlinked_storage_options():
    pmf = (0.45, 0.10, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02)
    P = profiles.population("random_mating", offspring_pmf=pmf, track_origin=True,
                            keep_genotypes="all")
    spec = P.spec(N, seed=1, genome={"kind": "unlinked_sites", "n_sites": 50}).to_dict()
    assert spec["mating"]["offspring"]["f"] == list(pmf)
    assert spec["keep_genotypes"] == "all" and spec["storage_options"] == {"track_origin": True}
    with pytest.raises(ProfileError, match="offspring_pmf"):
        profiles.population("random_mating", offspring_pmf=(0.5, 0.2))


def test_a_genome_map_object_is_accepted():
    gm = psg.GenomeMap.unlinked_sites(40)
    pop = profiles.population("random_mating", generations=2).build(100, seed=1, genome=gm)
    assert pop.n_generations == 3


def test_same_seed_same_population(rm):
    again = profiles.population("random_mating").build(N, seed=3, genome=GENOME)
    assert np.array_equal(np.asarray(rm.individuals.mother), np.asarray(again.individuals.mother))
    other = profiles.population("random_mating").build(N, seed=4, genome=GENOME)
    assert not np.array_equal(np.asarray(rm.individuals.mother),
                              np.asarray(other.individuals.mother))


def test_demes_input_checks():
    with pytest.raises(ProfileError, match="k must be >= 2"):
        profiles.population("demes", k=1)
    with pytest.raises(ProfileError, match="cannot fill"):
        profiles.population("demes", k=4).build(3, seed=1, genome=GENOME)


# -- the generations ascertainment (falconer's FRACTIONS) -----------------------------------------

def test_generations_samples_a_share_of_each_of_the_latest_generations(rm):
    A = profiles.ascertainment("generations", fractions=(0.2, 0.35, 0.6))
    assert A.check(rm).ok
    sc = A.sample(rm, seed=5)
    g = _gen(rm)[np.asarray(sc.cohort.idx)]
    assert set(g) == {3, 4, 5}
    for gen, f in ((3, 0.2), (4, 0.35), (5, 0.6)):
        assert abs((g == gen).sum() / N - f) < 0.07
    rec = profiles.build_record(sc)
    assert rec["cohort"]["mode"] == "unfitted"


def test_generations_one_is_the_whole_generation_and_zero_none(rm):
    sc = profiles.ascertainment("generations", fractions=(0.0, 0.5, 1.0)).sample(rm, seed=1)
    g = _gen(rm)[np.asarray(sc.cohort.idx)]
    assert (g == 5).sum() == N and 4 in set(g) and 3 not in set(g)
    with pytest.raises(ProfileError, match="at least one fraction"):
        profiles.ascertainment("generations", fractions=(0.0, 0.0))
    with pytest.raises(ProfileError, match="every fraction"):
        profiles.ascertainment("generations", fractions=(1.5,))


def test_generations_is_reproducible_and_pairs_across_fractions(rm):
    a = profiles.ascertainment("generations", fractions=(0.1,)).sample(rm, seed=9)
    b = profiles.ascertainment("generations", fractions=(0.3,)).sample(rm, seed=9)
    ia, ib = set(np.asarray(a.cohort.idx)), set(np.asarray(b.cohort.idx))
    assert ia <= ib                                     # the same people, monotone in the knob


# -- window ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["sparse_window", "sparse_all_ages", "dense"])
def test_window_presets_equal_the_sampling_designs(name):
    from popstatgensim.cohort.sampling import DESIGNS

    ours = profiles.ascertainment(name).design().to_dict()
    ref = SamplingDesign(name="window", **DESIGNS[name]).to_ascertainment().to_dict()
    assert ours == ref


def test_window_takes_the_sampling_design_knobs(rm):
    A = profiles.ascertainment("window", birth_window=(1800, 2100), fraction=0.1,
                               enrich_siblings=0.5, enrich_mates=0.5)
    notes = A.check(rm)
    assert notes.ok
    sc = A.sample(rm, seed=2)
    assert sc.n_eligible > 0 and len(sc.cohort.idx) >= 0.05 * sc.n_eligible
    assert sc.enriched.any()


def test_window_needs_birth_years():
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(20),
                         founders=psg.founders.Independent(n=40), seed=1)
    pop.run(2)
    with pytest.raises(IncompatibleError, match="no birth years"):
        profiles.ascertainment("sparse_window").sample(pop, seed=1)


# -- the null ascertainment -----------------------------------------------------------------------

def test_uniform_draws_exactly_n_or_a_fraction(rm):
    U = profiles.ascertainment("uniform", n=100, eligible={"generation": [-1]})
    sc = U.sample(rm, seed=1)
    assert len(sc.cohort.idx) == 100 and set(_gen(rm)[np.asarray(sc.cohort.idx)]) == {5}
    F = profiles.ascertainment("uniform", fraction=0.25).sample(rm, seed=1)
    assert abs(len(F.cohort.idx) / rm.individuals.n - 0.25) < 0.05


def test_uniform_input_checks():
    with pytest.raises(ProfileError, match="n or fraction, not both"):
        profiles.ascertainment("uniform", n=10, fraction=0.1)
    with pytest.raises(ProfileError, match="exactly one of n and fraction"):
        profiles.ascertainment("uniform").design()
    with pytest.raises(ProfileError, match="unknown filters"):
        profiles.ascertainment("uniform", n=1, eligible={"colour": 1})


def test_plain_null_is_everyone_in_the_latest_generations(rm):
    P = profiles.plain_null(n=50, generations=2)
    assert P.family.eligible == {"generation": [-1, -2]}
    sc = P.sample(rm, seed=1)
    assert set(_gen(rm)[np.asarray(sc.cohort.idx)]) <= {4, 5} and len(sc.cohort.idx) == 50
    assert profiles.plain_null(fraction=0.5, birth_window=(1900, 1990)).family.eligible == {
        "birth_year": [1900, 1990]}


def test_matched_null_has_the_eligibility_and_size_of_the_design(rm):
    A = profiles.ascertainment("generations", fractions=(0.2, 0.35, 0.6))
    sc = A.sample(rm, seed=5)
    M = profiles.matched_null(A, sc)
    assert M.family.eligible == {"generation": [-3, -2, -1]} and M.family.n == len(sc.cohort.idx)
    null = M.sample(rm, seed=6)
    assert len(null.cohort.idx) == len(sc.cohort.idx)
    assert set(_gen(rm)[np.asarray(null.cohort.idx)]) == {3, 4, 5}
    # given the drawn cohort alone, or a stated size
    assert profiles.matched_null(sc).family.n == len(sc.cohort.idx)
    assert profiles.matched_null(A, n=77).family.n == 77
    assert profiles.matched_null(A, fraction=0.1).family.fraction == 0.1
    with pytest.raises(ProfileError, match="needs a size"):
        profiles.matched_null(A)


def test_matched_null_of_a_window_follows_the_birth_window(rm):
    A = profiles.ascertainment("window", birth_window=(1900, 2100), fraction=0.2,
                               enrich_siblings=0.3)
    sc = A.sample(rm, seed=1)
    M = profiles.matched_null(A, sc)
    assert M.family.eligible == {"birth_year": [1900, 2100]}
    assert len(M.sample(rm, seed=2).cohort.idx) == len(sc.cohort.idx)


def test_matched_null_refuses_eligibility_that_depends_on_relatives():
    from popstatgensim.cohort.ascertainment import (Ascertainment, AtRisk, Base, RelativesIn,
                                                    Stage)

    asc = Ascertainment(name="x", stages=(
        Stage(name="a", at_risk=AtRisk(), link="log", base=Base(rate=0.1)),
        Stage(name="b", link="noisy_or",
              at_risk=AtRisk(relative_of="a", relations="mates"),
              terms=(RelativesIn(relation="mates", prob=0.5),))), sample=("a", "b"))
    with pytest.raises(ProfileError, match="depends on relatives"):
        profiles.matched_null(asc, n=5)


# -- realistic founders (D-0134) ------------------------------------------------------------------

@pytest.mark.parametrize("name", ["random_mating", "demes", "assortative"])
def test_realistic_founders_option(name):
    P = profiles.population(name)
    assert P.family.founders == "independent"
    if name != "demes":                       # drifted demes are not independent alleles
        assert profiles.statements(P)["population"]["founders.independent_alleles"].verdict \
            == "holds"
    R = profiles.population(name, founders="realistic")
    genome = {**GENOME, "n_sites": 1000}      # about half the sites polymorphic in the founders
    assert not R.modified and R.use == {"founders": "realistic"}
    assert R.data["founders"].name == "ukb_array" and R.digest != P.digest
    spec = R.spec(N, seed=3, genome=genome).to_dict()
    assert spec["founders"]["kind"] == "copying"
    base = spec["founders"]["base"]
    assert base["kind"] == ("structured" if name == "demes" else "independent")
    assert list(base["afs"]) == ["spectrum", "ukb_array"]
    pop = R.build(N, seed=3, genome=genome)
    assert pop.n_generations == P.family.generations + 1
    assert profiles.build_record(pop)["use"] == {"founders": "realistic"}


def test_lazy_realistic_founders_in_a_population():
    P = profiles.population("random_mating", founders="realistic")
    from popstatgensim.study.spec import PopulationSpec

    a = P.build(N, seed=4, genome=GENOME)
    lazy = P.spec(N, seed=4, genome=GENOME).to_dict()
    lazy["storage"] = "mosaic"
    lazy["storage_options"] = {"lazy_founders": True}
    b = psg.Population.from_spec(PopulationSpec.from_dict(lazy))
    last = a.individuals.generation_slice(a.n_generations - 1)
    assert np.array_equal(a.genome.haplotypes(last), b.genome.haplotypes(last))
    assert getattr(b.founders.haplotypes, "lazy", False)
