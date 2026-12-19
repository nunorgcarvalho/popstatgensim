"""Skipping modules (Population(skip=...)): the pedigree-only fast path and its guarantees."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.core.errors import MissingDataError
from popstatgensim.core.rng import Streams
from popstatgensim.founders import Copying, FromArrays, Independent, Structured
from popstatgensim.founders.base import NoAlleles
from popstatgensim.mating import Assortment, Mating, Offspring, Partners, Twins
from popstatgensim.population import BirthYearModel
from popstatgensim.population.structure import Dispersal, Structure
from popstatgensim.simulation.population import PEDIGREE_ONLY, resolve_skip

FORWARD = BirthYearModel(method="forward")


def _pedigree(pop) -> dict:
    """Every table column that makes up the pedigree, places and birth years included."""
    ind, un = pop.individuals, pop.unions
    out = {k: np.asarray(getattr(ind, k)) for k in ("mother", "father", "sex", "deme", "union",
                                                     "generation")}
    for k, a in ind.attrs.items():
        out[f"attr:{k}"] = np.asarray(a)
    for k in ("mother", "father"):
        out[f"union:{k}"] = np.asarray(getattr(un, k))
    return out


def _assert_same_pedigree(a, b) -> None:
    pa, pb = _pedigree(a), _pedigree(b)
    assert sorted(pa) == sorted(pb)
    for k in pa:
        np.testing.assert_array_equal(pa[k], pb[k], err_msg=k)


def _rich(skip=None, seed=3, traits=None, mating=None):
    """A population exercising every pedigree module: a map with dispersal and family moves,
    birth years with age-matched mating, multi-partner fertility and twins."""
    from popstatgensim import profiles

    fam = profiles.population("uk_1900_1970@3").family
    S = Structure.map(6, 5, 1500.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1),
                      births="unions", family_moves=fam.structure(1500).family_moves)
    D = S.n_demes
    if mating is None:
        mating = Mating(assortment=Assortment(r=0.9, on="age"),
                        offspring=Offspring.preset("ukb_parents"),
                        partners=Partners.preset("ukb_parents"), twins=Twins(mz=0.02, dz=0.02))
    pop = psg.Population(genome=psg.GenomeMap.human_like(300),
                         founders=Copying(base=Independent(n=S.n), panel_size=8),
                         structure=S, deme_map=np.full((1, D), 1.0 / D), seed=seed,
                         mating=mating, birth_years=FORWARD, traits=traits, skip=skip)
    return pop.run(3)


# -- the module set -------------------------------------------------------------------------------

def test_resolve_skip():
    assert resolve_skip(None) == frozenset()
    assert resolve_skip("traits") == {"traits"}
    assert resolve_skip("genome") == {"genome", "traits"}          # traits need the genome
    assert resolve_skip("pedigree_only") == set(PEDIGREE_ONLY)
    assert resolve_skip(["pedigree_only"]) == set(PEDIGREE_ONLY)
    with pytest.raises(ValueError, match="unknown modules"):
        resolve_skip(["meiosis"])


# -- founders without alleles ---------------------------------------------------------------------

@pytest.mark.parametrize("spec", [
    Independent(n=7),
    Structured.islands(3, 4, 0.1),
    Structured.grid(3, 5, 2, [0.05, 0.02, 0.01]),
    Structured.islands(2, 0, 0.2, admixture=("dirichlet", 1.0, 2.0), n_admixed=6),
    Copying(base=Structured.islands(2, 4, 0.1), panel_size=4),
    FromArrays(haplotypes=np.eye(4, 40, dtype=np.uint8), deme=np.array([1, 0]),
               deme_names=("a", "b")),
], ids=lambda s: type(s).__name__)
def test_layout_matches_the_drawn_founders(spec):
    mp = psg.GenomeMap.uniform(40)
    full = spec.generate(mp, Streams(9).get("founders"))
    lay = spec.layout(Streams(9).get("founders"))
    assert isinstance(lay.haplotypes, NoAlleles) and lay.n_sites == 0 and lay.n == full.n
    np.testing.assert_array_equal(lay.deme, full.deme)
    assert lay.deme_names == full.deme_names
    assert sorted(lay.attrs) == sorted(full.attrs)
    for k in full.attrs:
        np.testing.assert_array_equal(lay.attrs[k], full.attrs[k])
    with pytest.raises(MissingDataError, match="no alleles"):
        lay.haplotypes.block(0, 1)


# -- the pedigree is that of the full run ---------------------------------------------------------

def test_pedigree_only_equals_the_full_pedigree():
    full = _rich()
    ped = _rich(skip="pedigree_only")
    assert ped.skip == set(PEDIGREE_ONLY) and ped.genome is None
    assert ped.founders.n_sites == 0 and ped.map is not None
    assert int(np.asarray(ped.individuals.attrs["twin_mz"]).max()) == 1   # twins were drawn
    _assert_same_pedigree(full, ped)
    # kinship comes from the pedigree alone
    idx = np.arange(full.individuals.generation_slice(-1).start, full.n)[:200]
    assert (full.pedigree.kinship_matrix(idx) != ped.pedigree.kinship_matrix(idx)).nnz == 0
    np.testing.assert_allclose(full.positions(idx, at="residence"),
                               ped.positions(idx, at="residence"))


def test_traits_do_not_change_the_pedigree_unless_mating_reads_them():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=50), psg.Noise(var=0.5))
    full = _rich(traits=arch)
    assert full.values.traits() == ["y"]
    _assert_same_pedigree(full, _rich(skip="traits", traits=arch))
    _assert_same_pedigree(full, _rich(skip="pedigree_only", traits=arch))


def test_mating_on_a_skipped_trait_is_an_error():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=50), psg.Noise(var=0.5))
    with pytest.raises(MissingDataError, match="traits module is skipped"):
        _rich(skip="traits", traits=arch, mating=Mating(assortment=Assortment(r=0.5, on="y")))


# -- what a skipped module leaves -----------------------------------------------------------------

def test_skipping_traits_keeps_the_genome():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=50), psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.uniform(100), founders=Independent(n=50),
                         traits=arch, seed=1, skip="traits").run(2)
    assert pop.values.traits() == [] and pop.genotypes_available() == [0, 1, 2]
    assert pop.cohort().genotypes.dosages().shape == (50, 100)
    with pytest.raises(MissingDataError, match="traits module"):
        pop.add_trait("z", psg.Noise(var=1.0))
    with pytest.raises(MissingDataError, match="traits module"):
        pop.truth()


def test_without_the_genome_reads_of_genotypes_raise():
    pop = psg.Population(genome=None, founders=Independent(n=50), seed=1,
                         skip="pedigree_only").run(2)
    assert pop.map is None and pop.genome is None and pop.genotypes_available() == []
    assert "skip=" in repr(pop)
    with pytest.raises(MissingDataError, match="genome module"):
        pop.cohort().genotypes
    with pytest.raises(MissingDataError, match="genome module"):
        pop.redraw_founders(1)
    with pytest.raises(NotImplementedError, match="cannot be saved"):
        pop.save("unused")
    with pytest.raises(ValueError, match="mutation_rate"):
        psg.Population(genome=None, founders=Independent(n=50), seed=1, mutation_rate=1e-3,
                       skip="genome")
    with pytest.raises(TypeError, match="GenomeMap"):
        psg.Population(genome=None, founders=Independent(n=50), seed=1, skip="traits")


def test_family_structure_of_a_pedigree_only_cohort_classifies_by_pedigree():
    from popstatgensim.cohort import family_structure

    pop = _rich(skip="pedigree_only")
    fs = family_structure(pop.cohort(generations=[-2, -1]))
    assert fs is not None
    with pytest.raises(ValueError):
        family_structure(pop.cohort(), classify="king")


# -- specs and profiles ---------------------------------------------------------------------------

def test_spec_records_skip_and_rebuilds_the_population():
    pop = psg.Population(genome=psg.GenomeMap.uniform(100), founders=Independent(n=60), seed=4,
                         birth_years=FORWARD, skip="pedigree_only").run(2)
    d = pop.spec()
    assert d["skip"] == ["genome", "traits"]
    again = psg.Population.from_spec(d)
    assert again.skip == pop.skip
    _assert_same_pedigree(pop, again)
    plain = psg.Population(genome=psg.GenomeMap.uniform(100), founders=Independent(n=60),
                           seed=4).run(1)
    assert "skip" not in plain.spec()                # specs without skip are unchanged
    nomap = psg.Population(genome=None, founders=Independent(n=60), seed=4,
                           skip="genome").run(1)
    assert nomap.spec()["genome"] is None
    _assert_same_pedigree(nomap, psg.Population.from_spec(nomap.spec()))


def test_profile_builds_pedigree_only():
    from popstatgensim import profiles

    sim = profiles.simulation("ukb_like@5")  # @5: Copying-panel founders keep this test fast; @7 builds coalescent founders
    n = 3000
    full = sim.population_profile.build(n, 5)
    ped = sim.population_profile.build(n, 5, skip="pedigree_only")
    assert ped.genome is None
    _assert_same_pedigree(full, ped)
    rec = profiles.build_record(ped)
    assert any("modules skipped: genome, traits" in x for x in rec["notes"])
    assert sim.population_profile.spec(n, 5, skip="pedigree_only").skip == ("genome", "traits")
