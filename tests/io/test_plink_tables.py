"""PLINK 1 export (read back by the independent reader in helpers.plink_reader), ids,
phenotype/covariate tables and the GCTA GRM with the export ids."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from helpers.plink_reader import read_bed, read_text
from helpers.populations import rich_arch, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.io import (family_ids, individual_ids, write_covariates, write_grm,
                              write_phenotypes, write_plink)
from popstatgensim.io.plink import write_bed


# -- ids ----------------------------------------------------------------------------------------

def test_ids_and_families():
    pop = small_population(n=30, demes=1, structure=None, generations=2)
    idx = np.array([0, 5, pop.individuals.n - 1, pop.individuals.n - 2])
    iid = individual_ids(idx, "sim_")
    assert iid.tolist() == [f"sim_{i}" for i in idx.tolist()]
    fam = family_ids(pop, idx, "sim_")
    par = pop.individuals.parents_of(idx)
    assert fam[0] == "sim_0" and fam[1] == "sim_5"                    # founders: FID = IID
    assert fam[2] == f"sim_{par[2, 0]}_{par[2, 1]}"
    sibs = np.flatnonzero((pop.individuals.mother == par[2, 0]) & (pop.individuals.father == par[2, 1]))
    assert len(set(family_ids(pop, sibs, "sim_").tolist())) == 1
    assert family_ids(pop, idx, "sim_", fid="iid").tolist() == iid.tolist()
    assert family_ids(pop, idx, fid=np.full(4, "P1")).tolist() == ["P1"] * 4
    for bad in ("", "a b"):
        with pytest.raises(ValueError):
            individual_ids(idx, bad)
    with pytest.raises(ValueError):
        family_ids(pop, idx, fid="sibships")
    with pytest.raises(ValueError):
        family_ids(pop, idx, fid=np.array(["x"]))


# -- PLINK --------------------------------------------------------------------------------------

def test_plink_round_trip_with_independent_reader(tmp_path):
    pop = small_population(n=23, demes=1, structure=None, sites=50, generations=2)   # n % 4 != 0
    c = pop.cohort(generations=[1, 2])
    paths = write_plink(c, tmp_path / "out", block_size=7)
    assert [p.split(".")[-1] for p in paths] == ["bed", "bim", "fam"]
    x = read_bed(tmp_path / "out.bed", c.n, 50)
    np.testing.assert_array_equal(x, c.genotypes.dosages())
    bim = read_text(tmp_path / "out.bim")
    mp = pop.map
    assert [r[1] for r in bim] == [f"s{j}" for j in range(50)]
    assert [int(r[0]) for r in bim] == (np.asarray(mp.chrom) + 1).tolist()
    np.testing.assert_array_equal([float(r[2]) for r in bim], mp.pos_cm)      # exact cM
    assert [int(r[3]) for r in bim] == np.asarray(mp.pos_bp).tolist()
    assert {(r[4], r[5]) for r in bim} == {("A", "C")}
    fam = read_text(tmp_path / "out.fam")
    assert [r[1] for r in fam] == individual_ids(c.idx).tolist()
    par = pop.individuals.parents_of(c.idx)
    exported = lambda p: f"i{p}" if p in set(c.idx.tolist()) else "0"
    assert [r[2] for r in fam] == [exported(p) for p in par[:, 1]]           # PAT, if exported
    assert [r[3] for r in fam] == [exported(p) for p in par[:, 0]]           # MAT
    assert {r[2] for r in fam[: c.n // 2]} == {"0"}                          # generation 1
    assert all(r[2] != "0" for r in fam[c.n // 2:])                          # generation 2
    every = read_text(write_plink(c, tmp_path / "all", parents="all")[2])
    assert [r[2] for r in every] == [f"i{p}" for p in par[:, 1]]
    none = read_text(write_plink(c, tmp_path / "none", parents="none")[2])
    assert {(r[2], r[3]) for r in none} == {("0", "0")}
    with pytest.raises(ValueError, match="parents"):
        write_plink(c, tmp_path / "bad", parents="some")
    sex = np.asarray(pop.individuals.sex)[c.idx]
    assert [int(r[4]) for r in fam] == np.where(sex == 1, 1, 2).tolist()
    assert {r[5] for r in fam} == {"-9"}
    assert [r[0] for r in fam] == family_ids(pop, c.idx).tolist()
    # founders' parents are written as 0
    fam0 = read_text(write_plink(pop.cohort(generation=0), tmp_path / "f0")[2])
    assert {(r[2], r[3]) for r in fam0} == {("0", "0")} and all(r[0] == r[1] for r in fam0)


def test_plink_by_chromosome_site_subset_and_bare_view(tmp_path):
    pop = small_population(n=20, demes=1, structure=None, sites=60, n_chrom=3, generations=1)
    c = pop.cohort()
    sites = np.arange(5, 55, 3)
    paths = write_plink(c, tmp_path / "chr", sites=sites, by_chromosome=True)
    chrom = np.asarray(pop.map.chrom)[sites]
    codes = sorted(set((chrom + 1).tolist()))
    assert paths == [f"{tmp_path}/chr{k}.{e}" for k in codes for e in ("bed", "bim", "fam")]
    for k in codes:
        s = sites[chrom + 1 == k]
        x = read_bed(tmp_path / f"chr{k}.bed", c.n, s.size)
        np.testing.assert_array_equal(x, c.view(s).dosages())
        assert [r[1] for r in read_text(tmp_path / f"chr{k}.bim")] == [f"s{j}" for j in s]
    v = c.genotypes.subset(individuals=np.arange(5), sites=np.arange(10))
    write_plink(v, tmp_path / "bare")
    fam = read_text(tmp_path / "bare.fam")
    assert all(r[0] == r[1] and r[2] == r[3] == "0" and r[4] == "0" for r in fam)
    write_plink(v, tmp_path / "withpop", pop=pop)
    assert {r[4] for r in read_text(tmp_path / "withpop.fam")} <= {"1", "2"}
    with pytest.raises(ValueError, match="sites"):
        write_plink(v, tmp_path / "x", sites=[1])


def test_bed_frequencies_and_streaming(tmp_path):
    pop = small_population(n=37, demes=1, structure=None, sites=90, generations=1)
    v = pop.cohort().genotypes
    calls = []
    orig = type(v).packed_bed

    def spy(self, *a, **k):
        calls.append(self.m)
        return orig(self, *a, **k)

    type(v).packed_bed = spy
    try:
        f = write_bed(v, tmp_path / "x.bed", block_size=16)
    finally:
        type(v).packed_bed = orig
    assert max(calls) == 16 and sum(calls) == 90          # streamed, never the full matrix
    np.testing.assert_allclose(f, v.freq, rtol=0, atol=1e-15)


@pytest.mark.skipif(shutil.which("plink") is None, reason="plink 1.9 not on PATH")
def test_plink_binary_reads_the_files(tmp_path):
    pop = small_population(n=40, demes=1, structure=None, sites=80, generations=1)
    c = pop.cohort()
    write_plink(c, tmp_path / "g")
    subprocess.run(["plink", "--bfile", str(tmp_path / "g"), "--freq", "--allow-no-sex",
                    "--out", str(tmp_path / "f")], check=True, capture_output=True)
    assert "40 founders and 0 nonfounders" in open(tmp_path / "f.log").read()
    rows = read_text(tmp_path / "f.frq")[1:]
    a1 = np.array([r[2] for r in rows])
    maf = np.array([float(r[4]) for r in rows])
    p = c.genotypes.freq
    want = np.where(a1 == "A", p, 1 - p)
    np.testing.assert_allclose(maf, want, atol=1e-4)


# -- tables -------------------------------------------------------------------------------------

def test_phenotype_and_covariate_tables(tmp_path):
    pop = small_population(n=40, traits=rich_arch(), generations=1)
    c = pop.cohort()
    path = write_phenotypes(c, tmp_path / "p.tsv")
    rows = read_text(path)
    assert rows[0] == ["FID", "IID", "edu", "income"]
    assert [r[1] for r in rows[1:]] == individual_ids(c.idx).tolist()
    assert [r[0] for r in rows[1:]] == family_ids(pop, c.idx).tolist()
    np.testing.assert_array_equal([float(r[2]) for r in rows[1:]], c.phenotype("edu"))  # exact
    path = write_phenotypes(c, tmp_path / "g.phen", ["edu.additive", "income"], header=False,
                            missing="-9", id_prefix="P", fid="iid")
    rows = read_text(path)
    assert len(rows) == c.n and rows[0][0] == rows[0][1] == f"P{c.idx[0]}"
    np.testing.assert_array_equal([float(r[2]) for r in rows], c.phenotype("edu", "additive"))
    with pytest.raises(psg.MissingDataError):
        write_phenotypes(c, tmp_path / "x", ["nope"])
    path = write_covariates(c, tmp_path / "c.tsv", ["sex", "deme", "edu"], pcs=2)
    rows = read_text(path)
    assert rows[0] == ["FID", "IID", "sex", "deme", "edu", "PC1", "PC2"]
    assert [int(r[2]) for r in rows[1:]] == np.asarray(c.attr("sex")).tolist()
    with pytest.raises(ValueError):
        write_covariates(c, tmp_path / "x")


def test_missing_values_are_written_as_missing(tmp_path):
    pop = small_population(n=30, demes=1, structure=None, generations=2)
    pop.add_trait("late", psg.Noise(var=1.0))         # mosaic store: every generation evaluated
    c = pop.cohort()
    pop.values.set_generation("late", None, pop.individuals.generation_slice(-1),
                              np.full(pop.n_latest, np.nan))
    rows = read_text(write_phenotypes(c, tmp_path / "p.tsv", ["late"]))
    assert {r[2] for r in rows[1:]} == {"NA"}


def test_grm_export_uses_the_ids(tmp_path):
    pop = small_population(n=24, demes=1, structure=None, sites=80, traits=simple_arch(n_causal=20),
                           generations=1)
    c = pop.cohort()
    grm = c.grm()
    paths = write_grm(grm, tmp_path / "k", pop)
    ids = read_text(paths[2])
    assert [r[1] for r in ids] == individual_ids(c.idx).tolist()
    assert [r[0] for r in ids] == family_ids(pop, c.idx).tolist()
    tri = np.fromfile(paths[0], dtype=np.float32)
    r, s = np.tril_indices(c.n)
    np.testing.assert_allclose(tri, grm.K[r, s].astype(np.float32))
