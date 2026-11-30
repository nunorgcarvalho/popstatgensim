"""PLINK 2 export (.pgen/.pvar/.psam), read back with pgenlib's reader, and the allele
orientation checked against the plink2 binary when one is available."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess

import numpy as np
import pytest
from helpers.plink_reader import read_text
from helpers.populations import rich_arch, small_population

import popstatgensim as psg
from popstatgensim.io import export_bundle, individual_ids, write_pgen, write_plink
from popstatgensim.io.ids import sample_table

pgenlib = pytest.importorskip("pgenlib")

_PLINK2 = shutil.which("plink2") or os.path.expanduser("~/my_software/plink2")
needs_plink2 = pytest.mark.skipif(not os.access(_PLINK2, os.X_OK), reason="no plink2 binary")


def read_pgen(path, n: int, m: int) -> np.ndarray:
    """(n, m) ALT dosages read back with pgenlib."""
    r = pgenlib.PgenReader(os.fsencode(os.fspath(path)))
    assert r.get_raw_sample_ct() == n and r.get_variant_ct() == m
    buf = np.empty((m, n), dtype=np.int8)
    r.read_range(0, m, buf)
    r.close()
    return buf.T


def _rows(path):
    with open(path) as fh:
        return list(csv.reader(fh, delimiter="\t"))


def test_round_trip_two_generations_and_tables(tmp_path):
    pop = small_population(n=23, demes=1, structure=None, sites=50, generations=2)   # n % 4 != 0
    c = pop.cohort(generations=[1, 2])
    paths = write_pgen(c, tmp_path / "out", block_size=7, id_prefix="q_")
    assert [p.split("out", 1)[1] for p in paths] == [".pgen", ".pvar", ".psam", ".counted.tsv"]
    assert _rows(tmp_path / "out.counted.tsv") == [[f"s{j}", "A"] for j in range(50)]   # no header
    np.testing.assert_array_equal(read_pgen(tmp_path / "out.pgen", c.n, 50), c.genotypes.dosages())
    mp = pop.map
    pvar = _rows(tmp_path / "out.pvar")
    assert pvar[0] == ["#CHROM", "POS", "ID", "REF", "ALT", "CM"]
    assert [r[2] for r in pvar[1:]] == [f"s{j}" for j in range(50)]
    assert [int(r[0]) for r in pvar[1:]] == (np.asarray(mp.chrom) + 1).tolist()
    assert [int(r[1]) for r in pvar[1:]] == np.asarray(mp.pos_bp).tolist()
    np.testing.assert_array_equal([float(r[5]) for r in pvar[1:]], mp.pos_cm)
    assert {(r[3], r[4]) for r in pvar[1:]} == {("C", "A")}
    psam = _rows(tmp_path / "out.psam")
    assert psam[0] == ["#FID", "IID", "PAT", "MAT", "SEX"]
    t = sample_table(pop, c.idx, "q_", "sibship", "in_export")
    for k, row in enumerate(psam[1:]):
        assert row == [t["FID"][k], t["IID"][k], t["PAT"][k], t["MAT"][k], str(t["SEX"][k])]
    assert [r[1] for r in psam[1:]] == individual_ids(c.idx, "q_").tolist()
    assert any(r[2] != "0" for r in psam[1:]) and any(r[2] == "0" for r in psam[1:])
    # the same ids and sexes as the PLINK 1 .fam
    write_plink(c, tmp_path / "ref", id_prefix="q_")
    assert [r[:5] for r in read_text(tmp_path / "ref.fam")] == [r for r in psam[1:]]


def test_by_chromosome_and_site_subset(tmp_path):
    pop = small_population(n=30, demes=1, structure=None, sites=90, n_chrom=3, generations=1)
    c = pop.cohort()
    paths = write_pgen(c, tmp_path / "g" / "chr", by_chromosome=True, block_size=5)
    assert len(paths) == 12
    chrom = np.asarray(pop.map.chrom)
    for k in (1, 2, 3):
        s = np.flatnonzero(chrom + 1 == k)
        np.testing.assert_array_equal(read_pgen(tmp_path / "g" / f"chr{k}.pgen", c.n, s.size),
                                      c.view(s).dosages())
        assert {r[0] for r in _rows(tmp_path / "g" / f"chr{k}.pvar")[1:]} == {str(k)}
        assert _rows(tmp_path / "g" / f"chr{k}.counted.tsv") == [[f"s{j}", "A"] for j in s]
    sub = np.array([3, 4, 40, 41, 77])
    write_pgen(c, tmp_path / "sub", sites=sub)
    np.testing.assert_array_equal(read_pgen(tmp_path / "sub.pgen", c.n, 5), c.view(sub).dosages())
    assert [r[2] for r in _rows(tmp_path / "sub.pvar")[1:]] == [f"s{j}" for j in sub]


def test_bare_view_and_parents_rule(tmp_path):
    pop = small_population(n=20, demes=1, structure=None, sites=20, generations=1)
    c = pop.cohort()
    write_pgen(c.genotypes, tmp_path / "v")
    psam = _rows(tmp_path / "v.psam")
    assert {r[2] for r in psam[1:]} == {"0"} and {r[4] for r in psam[1:]} == {"0"}
    write_pgen(c, tmp_path / "all", parents="all")
    assert all(r[2] != "0" for r in _rows(tmp_path / "all.psam")[1:])
    write_pgen(c, tmp_path / "none", parents="none")
    assert {r[2] for r in _rows(tmp_path / "none.psam")[1:]} == {"0"}
    with pytest.raises(ValueError):
        write_pgen(c.genotypes, tmp_path / "bad", sites=[1])


def test_matches_plink1_writer(tmp_path):
    pop = small_population(n=17, demes=1, structure=None, sites=40, generations=1)
    c = pop.cohort()
    write_plink(c, tmp_path / "a")
    write_pgen(c, tmp_path / "a")
    bim, pvar = read_text(tmp_path / "a.bim"), _rows(tmp_path / "a.pvar")[1:]
    assert [(r[0], r[1], r[3]) for r in bim] == [(r[0], r[2], r[1]) for r in pvar]
    assert {(r[4], r[5]) for r in bim} == {("A", "C")} == {(r[4], r[3]) for r in pvar}


def test_missing_pgenlib_names_the_extra(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pgenlib", None)
    pop = small_population(n=10, demes=1, structure=None, sites=10, generations=0)
    with pytest.raises(psg.OptionalDependencyError, match=r"popstatgensim\[export\]"):
        write_pgen(pop.cohort(), tmp_path / "x")
    with pytest.raises(psg.OptionalDependencyError, match=r"popstatgensim\[export\]"):
        export_bundle(pop.cohort(), tmp_path / "b")
    export_bundle(pop.cohort(), tmp_path / "b", genotype_format="bed")      # no pgenlib needed


# -- bundle -------------------------------------------------------------------------------------

def test_bundle_default_is_pgen_and_formats(tmp_path):
    pop = small_population(n=25, demes=1, structure=None, sites=300, n_chrom=2,
                           traits=rich_arch(), generations=1)
    c = pop.cohort()
    man = export_bundle(c, tmp_path / "d")
    g = man["genotypes"]
    assert g["format"] == "plink2-pgen" and g["file_suffix"] == ".pgen"
    assert g["file_suffixes"] == [".pgen", ".pvar", ".psam", ".counted.tsv"]
    assert sorted(os.listdir(tmp_path / "d" / "genotypes")) == sorted(
        f"chr{k}.{e}" for k in (1, 2) for e in ("pgen", "pvar", "psam", "counted.tsv"))
    chrom = np.asarray(pop.map.chrom)
    for k in (1, 2):
        s = np.flatnonzero(chrom + 1 == k)
        np.testing.assert_array_equal(read_pgen(tmp_path / "d" / "genotypes" / f"chr{k}.pgen",
                                                c.n, s.size), c.view(s).dosages())
    # variants.tsv frequencies come from the pgen counts
    freq = [float(r[6]) for r in _rows(tmp_path / "d" / "variants.tsv")[1:]]
    np.testing.assert_allclose(freq, c.genotypes.freq, rtol=0, atol=1e-15)
    both = export_bundle(c, tmp_path / "e", genotype_format="both", by_chromosome=False)
    assert both["genotypes"]["format"] == "both"
    assert sorted(os.listdir(tmp_path / "e" / "genotypes")) == sorted(
        f"genotypes.{e}" for e in ("pgen", "pvar", "psam", "bed", "bim", "fam", "counted.tsv"))
    assert _rows(tmp_path / "e" / "genotypes" / "genotypes.counted.tsv") == [[f"s{j}", "A"] for j in range(300)]
    only = export_bundle(c, tmp_path / "f", genotype_format="bed")
    assert only["genotypes"]["format"] == "plink1-bed" and only["genotypes"]["file_suffix"] == ".bed"
    with pytest.raises(ValueError, match="genotype_format"):
        export_bundle(c, tmp_path / "g", genotype_format="vcf")
    assert not (tmp_path / "g").exists()


# -- allele orientation against the plink2 binary ----------------------------------------------

def _skewed_cohort():
    """Sites whose in-sample A frequency is far from 0.5 on both sides."""
    pop = small_population(n=150, demes=1, structure=None, sites=40, n_chrom=1, generations=0)
    c = pop.cohort()
    f = c.genotypes.freq
    assert (np.abs(f - 0.5) > 0.1).any()
    return pop, c


def _run(*args):
    return subprocess.run([_PLINK2, "--threads", "1", *map(str, args)], check=True,
                          capture_output=True, text=True)


@needs_plink2
def test_plink2_counts_A_as_alt(tmp_path):
    _, c = _skewed_cohort()
    write_pgen(c, tmp_path / "x")
    _run("--pfile", tmp_path / "x", "--freq", "--out", tmp_path / "x")
    rows = [line.split() for line in open(tmp_path / "x.afreq")][1:]
    ids = [r[1] for r in rows]
    assert ids == [f"s{j}" for j in range(c.genotypes.m)]
    assert {(r[2], r[3]) for r in rows} == {("C", "A")}
    np.testing.assert_allclose([float(r[-2]) for r in rows], c.genotypes.freq, atol=1e-6)
    # PLINK 1 .bed re-read by plink2 and the pgen agree on the counted allele
    write_plink(c, tmp_path / "x")
    _run("--bfile", tmp_path / "x", "--freq", "--out", tmp_path / "b")
    rb = [line.split() for line in open(tmp_path / "b.afreq")][1:]
    assert [(r[2], r[3], r[-2]) for r in rb] == [(r[2], r[3], r[-2]) for r in rows]


@needs_plink2
def test_plink2_glm_omit_ref_and_score_have_the_sign_of_A(tmp_path):
    """--glm omit-ref and --score estimate/apply effects of A (default --glm tests the
    non-major allele; see the io.plink2 notes)."""
    _, c = _skewed_cohort()
    write_pgen(c, tmp_path / "x")
    x = c.genotypes.dosages().astype(float)
    rng = np.random.default_rng(0)
    y = x[:, 0] * 1.0 - x[:, 1] * 1.0 + rng.normal(size=c.n)
    iid = individual_ids(c.idx).tolist()
    fid = [r[0] for r in _rows(tmp_path / "x.psam")[1:]]
    with open(tmp_path / "x.pheno", "w") as fh:
        fh.write("#FID\tIID\ty\n")
        fh.writelines(f"{f}\t{i}\t{v!r}\n" for f, i, v in zip(fid, iid, y.tolist()))
    _run("--pfile", tmp_path / "x", "--pheno", tmp_path / "x.pheno", "--glm", "allow-no-covars",
         "omit-ref", "--out", tmp_path / "x")
    res = [line.split("\t") for line in open(tmp_path / "x.y.glm.linear")]
    head, res = res[0], res[1:]
    a1, beta = head.index("A1"), head.index("BETA")
    assert {r[a1] for r in res} == {"A"}
    for j, r in enumerate(res):
        ref = np.polyfit(x[:, j], y, 1)[0]
        assert float(r[beta]) == pytest.approx(ref, abs=1e-3)
    # --score with weights on allele A: the score is weight * A dosage
    with open(tmp_path / "w.txt", "w") as fh:
        fh.writelines(f"s{j}\tA\t{0.5 if j == 0 else 0.0}\n" for j in range(x.shape[1]))
    _run("--pfile", tmp_path / "x", "--score", tmp_path / "w.txt", "1", "2", "3", "cols=+scoresums",
         "--out", tmp_path / "s")
    sc = [line.split() for line in open(tmp_path / "s.sscore")]
    col = sc[0].index("SCORE1_SUM")
    np.testing.assert_allclose([float(r[col]) for r in sc[1:]], 0.5 * x[:, 0], atol=1e-5)


@needs_plink2
def test_plink2_export_allele_counts_A_at_every_site(tmp_path):
    """The default --export A counts the non-major allele; with --export-allele and the
    .counted.tsv that write_pgen writes, it counts A everywhere (the module's invocation)."""
    _, c = _skewed_cohort()
    write_pgen(c, tmp_path / "x")
    _run("--pfile", tmp_path / "x", "--export", "A", "--out", tmp_path / "d")
    head = open(tmp_path / "d.raw").readline().split()
    assert any(h.endswith("_C") for h in head)                 # the default flips some sites
    _run("--pfile", tmp_path / "x", "--export", "A", "--export-allele", tmp_path / "x.counted.tsv",
         "--out", tmp_path / "a")
    rows = [line.split() for line in open(tmp_path / "a.raw")]
    assert rows[0][6:] == [f"s{j}_A" for j in range(c.genotypes.m)]
    np.testing.assert_array_equal(np.array([r[6:] for r in rows[1:]], dtype=int), c.genotypes.dosages())
    assert "variants updated." in open(tmp_path / "a.log").read()     # no unknown ids
