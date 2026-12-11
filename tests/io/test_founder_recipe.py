"""Saved populations store founders as a recipe by default (G-5, D-0098): reload gives
bit-identical genotypes; ``founders="alleles"`` round-trips the alleles; an incompatible recipe
is refused loudly."""

from __future__ import annotations

import json

import numpy as np
import pytest
from helpers.populations import rich_arch, same_population, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.founders import Copying, Independent, Structured
from popstatgensim.io import _json, read_manifest
from popstatgensim.io.population import FounderRecipeError


def _genotypes(pop):
    return pop.genome.genotypes(np.arange(pop.individuals.n))


def _edit_recipe(path, **changes):
    mf = path / "manifest.json"
    m = json.loads(mf.read_text())
    st = _json.decode(m["state"])
    st["founders"]["recipe"].update(changes)
    m["state"] = _json.encode(st, "state")
    mf.write_text(json.dumps(m))


def _founder_files(path):
    return read_manifest(path)["arrays"]["founders.npz"]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("demes", [1, 2])
def test_recipe_roundtrip_is_bit_identical(tmp_path, seed, lazy, demes):
    opts = {"lazy_founders": bool(lazy)}
    pop = small_population(n=80, demes=demes, traits=rich_arch(), generations=3, seed=seed,
                           storage_options=opts)
    path = pop.save(tmp_path / "p")
    assert "haplotypes" not in _founder_files(path)            # recipe by default
    q = psg.Population.load(path)
    same_population(pop, q)
    assert np.array_equal(_genotypes(pop), _genotypes(q))
    assert type(q.founders.haplotypes) is type(pop.founders.haplotypes)
    pop.run(1)
    q.run(1)
    same_population(pop, q)


@pytest.mark.parametrize("lazy_on_load", [None, True, False])
def test_lazy_choice_on_load_does_not_change_alleles(tmp_path, lazy_on_load):
    pop = small_population(n=60, demes=1, traits=simple_arch(), generations=2, seed=4)
    q = psg.Population.load(pop.save(tmp_path / "p"), lazy_founders=lazy_on_load)
    expected = True if lazy_on_load is None else lazy_on_load      # None follows the saved default (lazy)
    assert getattr(q.founders.haplotypes, "lazy", False) == expected
    assert np.array_equal(_genotypes(pop), _genotypes(q))


@pytest.mark.parametrize("spec", [
    Independent(n=40, afs=("beta", 0.3, 0.3)),
    Structured.islands(3, 15, 0.2, admixture=("dirichlet", 1.0, 2.0, 0.5), n_admixed=9),
    Copying(base=Independent(n=40), panel_size=6, switches_per_morgan=50.0),
])
@pytest.mark.parametrize("seed", [1, 2])
def test_founder_specs(tmp_path, spec, seed):
    pop = psg.Population(genome=psg.GenomeMap.uniform(300, n_chrom=2, morgans=2.0), founders=spec,
                         traits=simple_arch(), seed=seed)
    pop.run(2)
    q = psg.Population.load(pop.save(tmp_path / "p", founders="recipe"))
    same_population(pop, q)
    assert np.array_equal(pop.founders.haplotypes.block(0, 300), q.founders.haplotypes.block(0, 300))


def test_dense_store_and_founder_draw_key(tmp_path):
    pop = psg.Population(genome=psg.GenomeMap.uniform(200, n_chrom=2, morgans=2.0),
                         founders=Independent(n=50), traits=simple_arch(), seed=5, storage="dense",
                         founder_draw=7)
    pop.run(2)
    q = psg.Population.load(pop.save(tmp_path / "p"))
    same_population(pop, q)


def test_alleles_option_round_trips(tmp_path):
    pop = small_population(n=70, demes=2, traits=rich_arch(), generations=2, seed=2)
    path = pop.save(tmp_path / "full", founders="alleles")
    assert "haplotypes" in _founder_files(path)
    q = psg.Population.load(path)
    same_population(pop, q)
    assert np.array_equal(pop.founders.haplotypes.block(0, pop.map.n_sites),
                          q.founders.haplotypes.block(0, pop.map.n_sites))
    # the full file needs no recipe: it loads even if the recipe versions would be refused
    st = _json.decode(read_manifest(path)["state"])
    assert st["founders"]["form"] == "alleles" and st["founders"]["recipe"] is None


def test_recipe_file_is_smaller(tmp_path):
    pop = small_population(n=300, sites=4000, demes=1, traits=simple_arch(), generations=1)
    a = pop.save(tmp_path / "a", founders="recipe")
    b = pop.save(tmp_path / "b", founders="alleles")
    size = lambda p: (p / "founders.npz").stat().st_size
    assert size(a) < size(b) / 3   # freq and demes stay; the alleles go


def test_array_founders_fall_back_to_alleles_and_recipe_is_refused(tmp_path):
    base = small_population(n=20, demes=1, sites=120, linked=False)
    fa = psg.founders.FromArrays(haplotypes=base.founders.haplotypes.block(0, 120))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(120), founders=fa, seed=1)
    path = pop.save(tmp_path / "p")                         # auto -> alleles
    assert "haplotypes" in _founder_files(path)
    same_population(pop, psg.Population.load(path))
    with pytest.raises(ValueError, match="cannot be saved as a recipe"):
        pop.save(tmp_path / "q", founders="recipe")
    with pytest.raises(ValueError, match="founders must be"):
        pop.save(tmp_path / "r", founders="maybe")


@pytest.mark.parametrize("change, match", [
    ({"recipe_format": 99}, "recipe of format 99"),
    ({"founder_stream": 0}, "founder-stream version 0"),
    ({"fingerprint": "0" * 64}, "differ from the saved"),
    ({"seed": 12345}, "differ from the saved"),
])
def test_incompatible_recipe_is_refused(tmp_path, change, match):
    pop = small_population(n=40, demes=1, traits=simple_arch(), generations=1, seed=3)
    path = pop.save(tmp_path / "p")
    _edit_recipe(path, **change)
    with pytest.raises(FounderRecipeError, match=match):
        psg.Population.load(path)


def test_newer_container_format_is_refused(tmp_path):
    pop = small_population(n=30, demes=1, generations=1)
    path = pop.save(tmp_path / "p")
    mf = path / "manifest.json"
    m = json.loads(mf.read_text())
    m["format_version"] = 99
    mf.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="newer than"):
        psg.Population.load(path)
