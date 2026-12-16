"""Round trips of the first exporter: PLINK 1 and PLINK 2 genotypes, phenotype/covariate tables,
pedigrees and sample lists. Files are read back with independent readers (the bit-level .bed
decoder of helpers.plink_reader, csv, and the plink2 binary when available) and compared with
the cohort and the truth sidecar."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess

import numpy as np
import pytest
from helpers.plink_reader import read_bed
from helpers.populations import simple_arch, small_population

from popstatgensim.export import (PLINK_SEX, UKB_SEX, UNKNOWN_SEX, IdScheme, Layout,
                                  Missingness, Output, VariantScheme, export_cohort)
from popstatgensim.export.context import ExportContext
from popstatgensim.export.plink import pack_bed

_PLINK2 = shutil.which("plink2") or os.path.expanduser("~/my_software/plink2")
needs_plink2 = pytest.mark.skipif(not os.access(_PLINK2, os.X_OK), reason="no plink2 binary")

UKB_COLUMNS = {"eid": "iid", "31-0.0": "sex", "34-0.0": "year_of_birth", "50-0.0": "trait:y",
               "21001-0.0": "trait:y.additive"}
COVAR_COLUMNS = {"FID": "fid", "IID": "iid", "cov_SEX": "sex", "cov_AGE": "age",
                 "PC1": "pc:1", "PC2": "pc:2", "deme": "attr:deme"}


def _rows(path, sep="\t"):
    with open(path, newline="") as fh:
        return list(csv.reader(fh, delimiter=sep))


def _plink2(*args):
    out = subprocess.run([_PLINK2, "--threads", "1", "--memory", "2000", *map(str, args)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]


def layout(**changes) -> Layout:
    """The h2est-like test layout: per-chromosome bed and pgen, a UK Biobank-style CSV, a
    FID/IID covariate table, a pedigree, released and withdrawn sample lists."""
    base = Layout(
        name="test-ukb-like",
        ids=IdScheme(withdrawn=3),
        missingness=Missingness(genotype_max=0.1, genotype_fail=2, phenotype=0.1, covariate=0.05,
                                sex_unknown=0.1),
        outputs=(
            Output(writer="plink1", path="genotypes/bed/chr{chrom}"),
            Output(writer="plink2", path="genotypes/pgen/chr{chrom}", options={"parents": "in_export"}),
            Output(writer="table", path="phenotypes/ukb_main.csv", sex_coding="ukb",
                   options={"columns": UKB_COLUMNS, "sep": ",", "missing": ""}),
            Output(writer="table", path="phenotypes/covariates.tsv", sex_coding="plink",
                   options={"columns": COVAR_COLUMNS, "age_year": 2015}),
            Output(writer="table", path="phenotypes/pheno.tsv",
                   options={"columns": {"FID": "fid", "IID": "iid", "y": "trait:y"}}),
            Output(writer="pedigree", path="samples/families.ped"),
            Output(writer="sample_list", path="samples/released.txt"),
            Output(writer="sample_list", path="samples/withdrawn.txt",
                   options={"which": "withdrawn"}),
        ))
    return base.replace(**changes)


@pytest.fixture(scope="module")
def cohort():
    pop = small_population(n=60, demes=1, structure=None, sites=150, n_chrom=2, generations=2,
                           traits=simple_arch(n_causal=40))
    return pop.cohort(generations=[1, 2])        # n = 120 (not a multiple of 4 after subsetting)


@pytest.fixture(scope="module")
def export(cohort, tmp_path_factory):
    root = tmp_path_factory.mktemp("export") / "release"
    return export_cohort(cohort, root, layout(), seed=11)


def _truth(export):
    s = _rows(export.truth_root / "samples.tsv")
    v = _rows(export.truth_root / "variants.tsv")
    sh, vh = s[0], v[0]
    scol = {k: [r[i] for r in s[1:]] for i, k in enumerate(sh)}
    vcol = {k: [r[i] for r in v[1:]] for i, k in enumerate(vh)}
    return scol, vcol


def _expected_alt(cohort, export, rows):
    """(n, m) ALT dosages of the cohort at the exported sites (no missingness), in file order."""
    s, v = _truth(export)
    gi = np.array(s["global_index"], dtype=np.int64)
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    x = cohort.genotypes.dosages()[[pos[g] for g in gi]]
    return x[:, rows]


# -- genotypes ------------------------------------------------------------------------------------

def test_bed_round_trip_with_independent_reader(cohort, export):
    s, v = _truth(export)
    n = len(s["IID"])
    sites = np.array(v["site"], dtype=np.int64)
    chrom = np.array(v["CHROM"])
    miss_all = []
    for c in ("1", "2"):
        rows = np.flatnonzero(chrom == c)
        pre = export.root / f"genotypes/bed/chr{c}"
        x = read_bed(f"{pre}.bed", n, rows.size)
        want = _expected_alt(cohort, export, sites[rows])
        miss = x == 255
        np.testing.assert_array_equal(x[~miss], want[~miss])      # A1 = ALT = counted allele
        miss_all.append(miss)
        bim = _rows(f"{pre}.bim")
        assert [r[1] for r in bim] == [v["ID"][k] for k in rows]
        assert {r[0] for r in bim} == {c} and {r[2] for r in bim} == {"0"}
        assert [r[3] for r in bim] == [v["POS"][k] for k in rows]
        assert [(r[4], r[5]) for r in bim] == [(v["ALT"][k], v["REF"][k]) for k in rows]
        fam = [line.split(" ") for line in open(f"{pre}.fam").read().splitlines()]
        assert [r[1] for r in fam] == s["IID"] and [r[0] for r in fam] == s["FID"]
        assert {(r[2], r[3], r[5]) for r in fam} == {("0", "0", "-9")}
        np.testing.assert_array_equal(PLINK_SEX.decode([r[4] for r in fam]),
                                      np.array(s["sex_written"], dtype=np.int8))
    miss = np.concatenate(miss_all, axis=1)
    rate = np.array(v["missing_rate"], dtype=float)
    assert miss.any() and (rate > 0.1).sum() == 2
    # observed per-variant missingness follows the drawn rates (Binomial(n, rate), 6 sd)
    sd = np.sqrt(np.maximum(rate * (1 - rate), 1e-12) / n)
    assert (np.abs(miss.mean(axis=0) - rate) <= 6 * sd + 1e-12).all()
    # withdrawn samples are in the genotype files, under negative placeholders
    wd = np.array(s["withdrawn"]) == "1"
    assert sorted(np.array(s["IID"])[wd].tolist()) == ["-1", "-2", "-3"]


def test_pack_bed_codes():
    d = np.array([[0, 1, 2, -9, 2]], dtype=np.int8).T               # n = 5, one variant
    b = pack_bed(d)
    assert b.shape == (1, 2)
    assert b[0, 0] == (0b11 | 0b10 << 2 | 0b00 << 4 | 0b01 << 6) and b[0, 1] == 0b00


def test_minor_bed_decodes_once_per_output(cohort, tmp_path, monkeypatch):
    cohort = cohort.subset(slice(0, 117))  # padding in the final BED byte
    lay = layout(variants=VariantScheme(bim_a1="minor"),
                 outputs=(Output(writer="plink1", path="g{chrom}", options={"block_size": 7}),))
    visited = []
    blocks = ExportContext.genotype_blocks

    def counted(ctx, sl=None, block_size=None):
        for part, g in blocks(ctx, sl, block_size):
            visited.append(part)
            yield part, g

    monkeypatch.setattr(ExportContext, "genotype_blocks", counted)
    result = export_cohort(cohort, tmp_path / "rel", lay, seed=3)
    _, variants = _truth(result)
    assert all(part.stop - part.start <= 7 for part in visited)
    assert [j for part in visited for j in range(part.start, part.stop)] == list(range(len(variants["site"])))


def test_pgen_matches_bed_and_psam(cohort, export):
    pgenlib = pytest.importorskip("pgenlib")
    s, v = _truth(export)
    n = len(s["IID"])
    chrom = np.array(v["CHROM"])
    for c in ("1", "2"):
        m = int((chrom == c).sum())
        r = pgenlib.PgenReader(os.fsencode(str(export.root / f"genotypes/pgen/chr{c}.pgen")))
        assert r.get_raw_sample_ct() == n and r.get_variant_ct() == m
        buf = np.empty((m, n), dtype=np.int8)
        r.read_range(0, m, buf)
        r.close()
        x = read_bed(export.root / f"genotypes/bed/chr{c}.bed", n, m).astype(np.int8)
        x[x == -1] = -9                                             # 255 -> -9
        np.testing.assert_array_equal(buf.T, x)                    # same calls, same missing
        pvar = _rows(export.root / f"genotypes/pgen/chr{c}.pvar")
        assert pvar[0] == ["#CHROM", "POS", "ID", "REF", "ALT"]
        rows = np.flatnonzero(chrom == c)
        assert pvar[1:] == [[c, v["POS"][k], v["ID"][k], v["REF"][k], v["ALT"][k]] for k in rows]
    psam = _rows(export.root / "genotypes/pgen/chr1.psam")
    assert psam[0] == ["#FID", "IID", "PAT", "MAT", "SEX"]
    gi = np.array(s["global_index"], dtype=np.int64)
    par = cohort.pop.individuals.parents_of(gi)
    by_g = dict(zip(gi.tolist(), s["IID"]))
    for k, row in enumerate(psam[1:]):
        assert row[1] == s["IID"][k]
        assert row[2] == by_g.get(int(par[k, 1]), "0") and row[3] == by_g.get(int(par[k, 0]), "0")


@needs_plink2
def test_plink2_reads_the_genotypes(cohort, export, tmp_path):
    s, v = _truth(export)
    sites = np.array(v["site"], dtype=np.int64)
    chrom = np.array(v["CHROM"])
    rows = np.flatnonzero(chrom == "1")
    want = _expected_alt(cohort, export, sites[rows]).astype(float)
    bed = _rows(export.root / "genotypes/bed/chr1.bim")
    x = read_bed(export.root / "genotypes/bed/chr1.bed", len(s["IID"]), rows.size)
    want[x == 255] = np.nan
    allele = tmp_path / "alt.txt"
    allele.write_text("".join(f"{r[1]}\t{r[4]}\n" for r in bed))
    for flag, pre in (("--pfile", "genotypes/pgen/chr1"), ("--bfile", "genotypes/bed/chr1")):
        out = tmp_path / flag.strip("-")
        _plink2(flag, export.root / pre, "--export", "A", "--export-allele", allele,
                "--freq", "--missing", "--nonfounders", "--out", out)
        raw = _rows(f"{out}.raw")
        assert raw[0][6:] == [f"{r[1]}_{r[4]}" for r in bed]       # counts ALT at every site
        assert [r[1] for r in raw[1:]] == s["IID"]
        got = np.array([[np.nan if t == "NA" else float(t) for t in r[6:]] for r in raw[1:]])
        np.testing.assert_array_equal(got, want)
        afreq = _rows(f"{out}.afreq")
        alt = np.array([float(r[5]) for r in afreq[1:]])
        np.testing.assert_allclose(alt, np.nanmean(want, axis=0) / 2, rtol=0, atol=1e-6)
        assert [(r[2], r[3]) for r in afreq[1:]] == [(r[5], r[4]) for r in bed]   # REF, ALT
        vmiss = _rows(f"{out}.vmiss")
        assert [int(r[-3]) for r in vmiss[1:]] == np.isnan(want).sum(axis=0).tolist()
    # plink2's own bed -> pgen conversion gives our pgen's genotypes
    _plink2("--bfile", export.root / "genotypes/bed/chr1", "--make-pgen", "--out", tmp_path / "conv")
    pgenlib = pytest.importorskip("pgenlib")
    a, b = (pgenlib.PgenReader(os.fsencode(str(p))) for p in
            (tmp_path / "conv.pgen", export.root / "genotypes/pgen/chr1.pgen"))
    bufs = [np.empty((rows.size, len(s["IID"])), np.int8) for _ in range(2)]
    a.read_range(0, rows.size, bufs[0])
    b.read_range(0, rows.size, bufs[1])
    np.testing.assert_array_equal(*bufs)


@needs_plink2
def test_bim_a1_minor_like_plink19(cohort, tmp_path):
    lay = layout(variants=VariantScheme(bim_a1="minor", bim_cm="map", chrom_style="chr"),
                 outputs=(Output(writer="plink1", path="g"),))
    r = export_cohort(cohort, tmp_path / "rel", lay, seed=3)
    s, v = _truth(r)
    bim = _rows(tmp_path / "rel/g.bim")
    assert bim[0][0] == "chr1" and float(bim[-1][2]) > 0                # cM from the map
    x = read_bed(tmp_path / "rel/g.bed", len(s["IID"]), len(bim)).astype(float)
    x[x == 255] = np.nan
    alt = _expected_alt(cohort, r, np.array(v["site"], dtype=np.int64)).astype(float)
    a1_alt = np.array([b[4] == a for b, a in zip(bim, v["ALT"])])
    assert not a1_alt.all() and a1_alt.any()
    np.testing.assert_array_equal(np.where(a1_alt, alt, 2 - alt)[~np.isnan(x)], x[~np.isnan(x)])
    assert (np.nanmean(x, axis=0) <= 1.0 + 1e-12).all()                  # A1 is the minor allele
    _plink2("--bfile", tmp_path / "rel/g", "--freq", "--out", tmp_path / "f")
    afreq = _rows(tmp_path / "f.afreq")
    assert all(float(r[5]) <= 0.5 + 1e-9 for r in afreq[1:])            # plink2: A1 read as ALT


# -- sex coding round trips (both codings, unknown never becomes a valid code) --------------------

@needs_plink2
def test_sex_round_trips_in_plink_and_ukb_codings(cohort, export, tmp_path):
    s, _ = _truth(export)
    written = np.array(s["sex_written"], dtype=np.int8)
    true = np.array(s["sex"], dtype=np.int8)
    assert (written == UNKNOWN_SEX).sum() == 12                         # 10% of 120
    np.testing.assert_array_equal(written[written >= 0], true[written >= 0])
    # PLINK coding: plink2 reads the .fam; unknown comes back as NA, not as a sex
    _plink2("--bfile", export.root / "genotypes/bed/chr1", "--make-just-psam", "--out",
            tmp_path / "p")
    psam = _rows(tmp_path / "p.psam")
    sex_col = psam[0].index("SEX")
    np.testing.assert_array_equal(PLINK_SEX.decode([r[sex_col] for r in psam[1:]], ["NA"]),
                                  written)
    # UKB coding: 1/0 with unknown as the empty missing value, never "0" (= female)
    released = np.array(s["withdrawn"]) == "0"
    ukb = _rows(export.root / "phenotypes/ukb_main.csv", ",")
    assert ukb[0] == list(UKB_COLUMNS)
    codes = [r[1] for r in ukb[1:]]
    assert set(codes) == {"0", "1", ""}
    np.testing.assert_array_equal(UKB_SEX.decode(codes, [""]), written[released])
    unknown = written[released] == UNKNOWN_SEX
    assert all(c == "" for c, u in zip(codes, unknown) if u)
    # the PLINK-coded covariate table of the same export says the same sexes
    cov = _rows(export.root / "phenotypes/covariates.tsv")
    np.testing.assert_array_equal(PLINK_SEX.decode([r[2] for r in cov[1:]], ["NA"]),
                                  written[released])
    # reading the PLINK file with the UKB coding is caught, not silently turned into females
    with pytest.raises(ValueError, match="unrecognized ukb"):
        UKB_SEX.decode([r[2] for r in cov[1:]], ["NA"])


# -- tables ---------------------------------------------------------------------------------------

def test_phenotype_and_covariate_tables(cohort, export):
    s, _ = _truth(export)
    gi = np.array(s["global_index"], dtype=np.int64)
    released = np.array(s["withdrawn"]) == "0"
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    order = np.array([pos[g] for g in gi[released]])
    y, ya = cohort.phenotype("y")[order], cohort.phenotype("y", "additive")[order]
    ukb = _rows(export.root / "phenotypes/ukb_main.csv", ",")
    assert [r[0] for r in ukb[1:]] == np.array(s["IID"])[released].tolist()
    got = np.array([np.nan if r[3] == "" else float(r[3]) for r in ukb[1:]])
    ok = ~np.isnan(got)
    np.testing.assert_array_equal(got[ok], y[ok])                       # exact (shortest repr)
    assert 0 < (~ok).sum() < 0.3 * ok.size                              # rate 0.1, n = 117
    comp = np.array([np.nan if r[4] == "" else float(r[4]) for r in ukb[1:]])
    np.testing.assert_array_equal(comp[~np.isnan(comp)], ya[~np.isnan(comp)])
    # the same trait is missing for the same samples in every table
    ph = _rows(export.root / "phenotypes/pheno.tsv")
    assert ph[0] == ["FID", "IID", "y"]
    assert [r[2] == "NA" for r in ph[1:]] == (~ok).tolist()
    # covariates: age = age_year - birth year; PCs; attribute; header as configured
    cov = _rows(export.root / "phenotypes/covariates.tsv")
    assert cov[0] == list(COVAR_COLUMNS)
    yob = {r[0]: r[2] for r in ukb[1:]}
    for r in cov[1:]:
        if r[3] != "NA" and yob[r[1]] != "":
            assert int(r[3]) == 2015 - int(yob[r[1]])
    assert all(1890 < int(x) < 2000 for x in yob.values() if x)
    pcs = cohort.pca(2).scores[order]
    pc1 = np.array([np.nan if r[4] == "NA" else float(r[4]) for r in cov[1:]])
    m = ~np.isnan(pc1)
    np.testing.assert_allclose(pc1[m], pcs[m, 0], rtol=0, atol=1e-12)
    assert {r[6] for r in cov[1:]} <= {"0", "NA"}


@needs_plink2
def test_plink2_reads_the_tables(export, tmp_path):
    """plink2 joins the FID/IID tables to the genotype samples by id and reads NA as missing."""
    _plink2("--pfile", export.root / "genotypes/pgen/chr1", "--pheno",
            export.root / "phenotypes/pheno.tsv", "--covar",
            export.root / "phenotypes/covariates.tsv", "--covar-name", "cov_AGE", "PC1",
            "--make-just-psam", "--write-covar", "--out", tmp_path / "t")
    psam = _rows(tmp_path / "t.psam")
    ph = {r[1]: r[2] for r in _rows(export.root / "phenotypes/pheno.tsv")[1:]}
    yi = psam[0].index("y")
    for r in psam[1:]:
        want = ph.get(r[1], "NA")                                       # withdrawn: no row
        assert (r[yi] == "NA") == (want == "NA")
        if want != "NA":
            assert float(r[yi]) == pytest.approx(float(want), rel=1e-5, abs=1e-5)   # 6 digits
    cov = _rows(tmp_path / "t.cov")
    assert cov[0][-2:] == ["cov_AGE", "PC1"]


def test_pedigree_and_sample_lists(cohort, export):
    s, _ = _truth(export)
    gi = np.array(s["global_index"], dtype=np.int64)
    released = np.array(s["withdrawn"]) == "0"
    iid = np.array(s["IID"])
    ped = _rows(export.root / "samples/families.ped")
    assert ped[0] == ["FID", "IID", "FATHER_ID", "MOTHER_ID"]
    assert [r[1] for r in ped[1:]] == iid[released].tolist()
    by_g = {g: i for g, i, rel in zip(gi.tolist(), iid.tolist(), released) if rel}
    par = cohort.pop.individuals.parents_of(gi[released])
    assert [r[2] for r in ped[1:]] == [by_g.get(int(p), "0") for p in par[:, 1]]
    assert [r[3] for r in ped[1:]] == [by_g.get(int(p), "0") for p in par[:, 0]]
    assert any(r[2] != "0" for r in ped[1:])                            # generation 2 has parents
    rel = _rows(export.root / "samples/released.txt")
    assert rel == [[f, i] for f, i, k in zip(s["FID"], iid, released) if k]
    wd = _rows(export.root / "samples/withdrawn.txt")
    assert sorted(r[1] for r in wd) == ["-1", "-2", "-3"] and all(r[0] == r[1] for r in wd)


def test_no_simulation_ids_in_the_release(cohort, export):
    """Nothing in the release tree names a global index or the simulator's site names."""
    s, v = _truth(export)
    for p in export.files:
        if p.suffix in (".bed", ".pgen"):
            continue
        text = p.read_text()
        assert "\ts0\t" not in text and "i0 " not in text
    assert all(x.isdigit() or x.startswith("-") for x in s["IID"])
    assert all(x.startswith("rs") for x in v["ID"])


# -- phased pgen ------------------------------------------------------------------------------

def test_plink2_phased_haplotypes_round_trip(cohort, tmp_path):
    """phased=True stores maternal|paternal ALT alleles; pgenlib reads them back and the
    unphased genotype of the same export is their sum; plink2 agrees through VCF."""
    pgenlib = pytest.importorskip("pgenlib")
    lay = layout(outputs=(Output(writer="plink2", path="g/chr{chrom}", options={"phased": True}),
                          Output(writer="plink2", path="u/chr{chrom}")))
    r = export_cohort(cohort, tmp_path / "rel", lay, seed=5)
    s, v = _truth(r)
    sites = np.array(v["site"], dtype=np.int64)
    rows = np.flatnonzero(np.array(v["CHROM"]) == "1")
    n = len(s["IID"])
    reader = pgenlib.PgenReader(os.fsencode(str(r.root / "g/chr1.pgen")))
    assert reader.hardcall_phase_present()
    h = np.empty((rows.size, 2 * n), np.int32)
    ph = np.empty((rows.size, n), np.uint8)
    reader.read_alleles_and_phasepresent_range(0, rows.size, h, ph)
    miss = h[:, 0::2] < 0
    assert (h[:, 1::2] < 0).tolist() == miss.tolist()
    assert ph[~miss].all()
    u = pgenlib.PgenReader(os.fsencode(str(r.root / "u/chr1.pgen")))
    g = np.empty((rows.size, n), np.int8)
    u.read_range(0, rows.size, g)
    np.testing.assert_array_equal(np.where(miss, -9, h[:, 0::2] + h[:, 1::2]), g)
    # the first allele is the maternal haplotype of the cohort
    gi = np.array(s["global_index"], dtype=np.int64)
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    haps = cohort.genotypes.store.haplotypes(gi, cohort.genotypes.sites[sites[rows]])
    np.testing.assert_array_equal(h[:, 0::2][~miss], haps[:, 0].T[~miss])
    np.testing.assert_array_equal(h[:, 1::2][~miss], haps[:, 1].T[~miss])
    assert (haps[:, 0] != haps[:, 1]).any()                    # the test can tell the two apart
    if shutil.which("plink2") or os.access(_PLINK2, os.X_OK):
        _plink2("--pfile", r.root / "g/chr1", "--export", "vcf", "--out", tmp_path / "v")
        body = [l.split("\t") for l in open(f"{tmp_path}/v.vcf") if not l.startswith("#")]
        gt = np.array([[c[:3] for c in b[9:]] for b in body])
        a1 = np.where(miss, ".", h[:, 0::2].astype(str))
        a2 = np.where(miss, ".", h[:, 1::2].astype(str))
        np.testing.assert_array_equal(gt, np.char.add(np.char.add(a1, "|"), a2))
