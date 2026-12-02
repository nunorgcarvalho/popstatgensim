"""Biobank presets (export/presets.py, biobank.py, ages.py): UK Biobank-like and All of Us-like
layouts round trip through independent readers; FinnGen- and Estonia-like stubs run; the age hook."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from datetime import date

import numpy as np
import pytest
from helpers.plink_reader import read_bed
from helpers.populations import simple_arch, small_population

import popstatgensim as psg
from popstatgensim.cohort import SamplingDesign, sample_cohort
from popstatgensim.export import (PLINK_SEX, PRESETS, UKB_SEX, UNKNOWN_SEX, ExportContext, Layout,
                                  Missingness, Output, SexCoding, conventions, export_cohort,
                                  preset, preset_names, sex_coding)
from popstatgensim.export.king import kinship_threshold
from popstatgensim.population import assign_birth_years

_PLINK2 = shutil.which("plink2") or os.path.expanduser("~/my_software/plink2")
needs_plink2 = pytest.mark.skipif(not os.access(_PLINK2, os.X_OK), reason="no plink2 binary")


def _rows(path, sep="\t"):
    with open(path, newline="") as fh:
        return list(csv.reader(fh, delimiter=sep))


def _table(path, sep="\t"):
    r = _rows(path, sep)
    return {k: [row[i] for row in r[1:]] for i, k in enumerate(r[0])}


def _plink2(*args):
    out = subprocess.run([_PLINK2, "--threads", "1", "--memory", "2000", *map(str, args)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]


def _truth(export):
    s, v = _table(export.truth_root / "samples.tsv"), _table(export.truth_root / "variants.tsv")
    return s, v


@pytest.fixture(scope="module")
def cohort():
    pop = small_population(n=60, demes=1, structure=None, sites=150, n_chrom=2, generations=2,
                           traits=simple_arch(n_causal=40))
    return pop.cohort(generations=[1, 2])


@pytest.fixture(scope="module")
def sampled():
    """A cohort with related pairs and drawn birth years (no traits)."""
    pop = psg.Population(genome=psg.GenomeMap.human_like(3000, n_chrom=3),
                         founders=psg.founders.Independent(n=300), seed=6, storage="mosaic")
    pop.run(5)
    assign_birth_years(pop)
    return sample_cohort(pop, SamplingDesign.sparse_all_ages(fraction=0.3, enrich=0.5)).cohort


# -- the registry ---------------------------------------------------------------------------------

def test_presets_build_validate_and_round_trip():
    assert preset_names() == ["ukb_like", "aou_like", "finngen_like", "estonia_like"]
    for name in preset_names():
        lay = preset(name)
        assert lay.name == name and Layout.from_dict(lay.to_dict()) == lay
        conv = conventions(name)
        assert conv and {c.status for c in conv} <= {"public", "h2est", "placeholder"}
        assert any(c.status == "placeholder" for c in conv)
    with pytest.raises(KeyError, match="no preset"):
        preset("nope")


def test_stubs_are_almost_all_placeholders():
    for name in ("finngen_like", "estonia_like"):
        conv = conventions(name)
        assert sum(c.status == "placeholder" for c in conv) >= len(conv) / 2


def test_file_names_hold_placeholder_tokens_not_release_identifiers():
    # application ids / participant counts appear in UK Biobank file names as ukb<app>_..._s<n>;
    # the preset keeps the documentation's letters, never digits
    import re

    for name in preset_names():
        lay = preset(name)
        assert all(re.search(r"ukb\d|_s\d|_R\d", o.path) is None for o in lay.outputs)
        for c in conventions(name):
            assert re.search(r"ukb\d|_s\d{2,}", c.value) is None, (name, c)


def test_sex_codings_are_distinct_and_never_default_unknown_to_a_valid_code():
    for name in ("omop", "omop_sex_at_birth", "text", "letter"):
        c = sex_coding(name)
        enc = c.encode(np.array([1, 0, UNKNOWN_SEX]), "NA")
        assert enc[0] == c.male and enc[1] == c.female and enc[2] not in (c.male, c.female)
    assert sex_coding("omop").encode(np.array([UNKNOWN_SEX]), "NA")[0] == "0"
    assert isinstance(sex_coding("letter"), SexCoding)


# -- UK Biobank-like ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ukb(cohort, tmp_path_factory):
    lay = preset("ukb_like", withdrawn=3, traits={"50-0.0": "trait:y"}, n_pcs=4, relatedness=False,
                 missingness=Missingness(genotype_max=0.1, genotype_fraction=0.8, phenotype=0.1,
                                         sex_unknown=0.1))
    return export_cohort(cohort, tmp_path_factory.mktemp("ukb") / "release", lay, seed=21)


def test_ukb_file_set_and_names(ukb):
    names = sorted(p.relative_to(ukb.root).as_posix() for p in ukb.files)
    assert names == sorted([
        "genotypes/ukb_cal_chr1_v2.bed", "genotypes/ukb_snp_chr1_v2.bim",
        "genotypes/ukb_cal_chr2_v2.bed", "genotypes/ukb_snp_chr2_v2.bim",
        "genotypes/ukbA_cal_v2_sP.fam", "genotypes/ukb_sqc_v2.txt",
        "phenotypes/ukb_main.csv", "samples/withdrawn.csv"])
    man = json.loads((ukb.truth_root / "export.json").read_text())
    assert man["layout"]["name"] == "ukb_like"
    conv = man["conventions"]
    assert {c["status"] for c in conv} == {"public", "h2est", "placeholder"}
    # one .fam listed once, though each chromosome writes it
    assert sum(f["path"].endswith(".fam") for f in man["files"]) == 1


def test_ukb_genotypes_round_trip(cohort, ukb):
    s, v = _truth(ukb)
    n = len(s["IID"])
    fam = [line.split(" ") for line in (ukb.root / "genotypes/ukbA_cal_v2_sP.fam").read_text()
           .splitlines()]
    assert [r[1] for r in fam] == s["IID"] and [r[0] for r in fam] == s["FID"]
    assert {r[5] for r in fam} == {"Batch_b001"} and {(r[2], r[3]) for r in fam} == {("0", "0")}
    assert all(len(i) == 7 and i.isdigit() for i, w in zip(s["IID"], s["withdrawn"]) if w == "0")
    assert sorted(i for i, w in zip(s["IID"], s["withdrawn"]) if w == "1") == ["-1", "-2", "-3"]
    written = np.array(s["sex_written"], dtype=np.int8)
    np.testing.assert_array_equal(PLINK_SEX.decode([r[4] for r in fam]), written)
    gi = np.array(s["global_index"], dtype=np.int64)
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    x_all = cohort.genotypes.dosages()[[pos[g] for g in gi]]
    for c in ("1", "2"):
        rows = np.flatnonzero(np.array(v["CHROM"]) == c)
        bim = _rows(ukb.root / f"genotypes/ukb_snp_chr{c}_v2.bim", "\t")
        assert [r[1] for r in bim] == [v["ID"][k] for k in rows]
        assert all(r[1].startswith("rs") and r[0] == c for r in bim)
        x = read_bed(ukb.root / f"genotypes/ukb_cal_chr{c}_v2.bed", n, rows.size).astype(float)
        x[x == 255] = np.nan
        alt = x_all[:, np.array(v["site"], dtype=np.int64)[rows]].astype(float)
        a1_alt = np.array([b[4] == v["ALT"][k] for b, k in zip(bim, rows)])
        assert (a1_alt.any() and not a1_alt.all()) or c == "2"      # A1 = minor: a mix
        ok = ~np.isnan(x)
        np.testing.assert_array_equal(np.where(a1_alt, alt, 2 - alt)[ok], x[ok])
        assert (np.nanmean(x, axis=0) <= 1.0 + 1e-12).all()


@needs_plink2
def test_ukb_plink2_reads_the_three_separately_named_files(ukb, tmp_path):
    s, _ = _truth(ukb)
    g = ukb.root / "genotypes"
    _plink2("--bed", g / "ukb_cal_chr1_v2.bed", "--bim", g / "ukb_snp_chr1_v2.bim", "--fam",
            g / "ukbA_cal_v2_sP.fam", "--make-just-psam", "--missing", "--out", tmp_path / "p")
    psam = _rows(tmp_path / "p.psam")
    assert [r[1] for r in psam[1:]] == s["IID"]
    sex = psam[0].index("SEX")
    np.testing.assert_array_equal(PLINK_SEX.decode([r[sex] for r in psam[1:]], ["NA"]),
                                  np.array(s["sex_written"], dtype=np.int8))


def test_ukb_main_csv(cohort, ukb):
    s, _ = _truth(ukb)
    released = np.array(s["withdrawn"]) == "0"
    t = _table(ukb.root / "phenotypes/ukb_main.csv", ",")
    assert list(t) == ["eid", "31-0.0", "34-0.0", "52-0.0", "21003-0.0", "50-0.0"]
    assert t["eid"] == np.array(s["IID"])[released].tolist()
    codes = t["31-0.0"]
    assert set(codes) == {"0", "1", ""}                         # unknown is empty, never "0"
    written = np.array(s["sex_written"], dtype=np.int8)[released]
    np.testing.assert_array_equal(UKB_SEX.decode(codes, [""]), written)
    for yob, month, age in zip(t["34-0.0"], t["52-0.0"], t["21003-0.0"]):
        assert (yob == "") == (age == "")
        if yob:
            assert int(age) == 2010 - int(yob)                  # reference year 2010
        if month:
            assert 1 <= int(month) <= 12
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    gi = np.array(s["global_index"], dtype=np.int64)[released]
    y = cohort.phenotype("y")[[pos[g] for g in gi]]
    got = np.array([np.nan if x == "" else float(x) for x in t["50-0.0"]])
    np.testing.assert_array_equal(got[~np.isnan(got)], y[~np.isnan(got)])
    assert 0 < np.isnan(got).sum() < 0.3 * got.size


def test_ukb_sample_qc_follows_fam_order(ukb):
    s, _ = _truth(ukb)
    text = (ukb.root / "genotypes/ukb_sqc_v2.txt").read_text().splitlines()
    head = text[0].split(" ")
    assert head[:3] == ["genotyping.array", "Inferred.Gender", "het.missing.outliers"]
    assert head[-5:] == ["used.in.pca.calculation", "PC1", "PC2", "PC3", "PC4"]
    assert len(text) - 1 == len(s["IID"])                       # every fam row, withdrawn too
    col = {k: i for i, k in enumerate(head)}
    sexes = [r.split(" ")[col["Inferred.Gender"]] for r in text[1:]]
    written = np.array(s["sex_written"], dtype=np.int8)
    for sx, w in zip(sexes, written):
        assert sx == {1: "M", 0: "F", UNKNOWN_SEX: "NA"}[int(w)]
    assert all(r.split(" ")[col["used.in.pca.calculation"]] == "1" for r in text[1:])
    assert all(np.isfinite(float(r.split(" ")[col["PC1"]])) for r in text[1:])


def test_ukb_withdrawn_list(ukb):
    lines = (ukb.root / "samples/withdrawn.csv").read_text().split()
    assert sorted(lines) == ["-1", "-2", "-3"]


def test_ukb_relatedness_file(sampled, tmp_path):
    lay = preset("ukb_like", n_pcs=2, missingness=Missingness(genotype_max=0.05))
    both = lay.replace(outputs=lay.outputs + (
        Output(writer="king.kin0", path="ref.kin0", options={"max_degree": 3}),))
    r = export_cohort(sampled, tmp_path / "rel", both, seed=3)
    text = (r.root / "genotypes/ukbA_rel_sP.txt").read_text().splitlines()
    assert text[0] == "ID1 ID2 HetHet IBS0 Kinship" and len(text) > 10
    rel = [x.split(" ") for x in text[1:]]
    ref = _rows(r.root / "ref.kin0")[1:]
    assert [(a[0], a[1]) for a in rel] == [(b[1], b[3]) for b in ref]
    np.testing.assert_allclose([float(a[4]) for a in rel], [float(b[7]) for b in ref], atol=5e-5)
    assert min(float(a[4]) for a in rel) > kinship_threshold(3)
    s, _ = _truth(r)
    assert {x for a in rel for x in a[:2]} <= set(s["IID"])
    assert all(len(a[0]) == 7 for a in rel)
    prof = json.loads((r.truth_root / "evidence_profile.json").read_text())
    assert prof["genotypes/ukbA_rel_sP.txt"]["profile"] == "ukb_rel"


def test_export_cohort_accepts_a_preset_name(cohort, tmp_path):
    r = export_cohort(cohort, tmp_path / "byname", "ukb_like", seed=1, overwrite=True)
    assert (r.root / "phenotypes/ukb_main.csv").exists()
    assert r.manifest["layout"]["name"] == "ukb_like"


# -- the age hook ---------------------------------------------------------------------------------

def test_age_hook_gives_per_individual_ages(cohort, tmp_path):
    def run(hook, seed=4):
        lay = preset("ukb_like", relatedness=False, age_hook=hook)
        r = export_cohort(cohort, tmp_path / f"h{hook is not None}{seed}", lay, seed=seed,
                          overwrite=True)
        return _table(r.root / "phenotypes/ukb_main.csv", ",")

    base, hooked = run(None), run("helpers.age_hooks:visit_age")
    d = np.array([int(a) - 2010 + int(y) for a, y in zip(hooked["21003-0.0"],
                                                          hooked["34-0.0"])])
    assert set(d.tolist()) <= {0, 1, 2, 3, 4} and len(set(d.tolist())) > 1
    assert all(int(a) == 2010 - int(y) for a, y in zip(base["21003-0.0"], base["34-0.0"]))
    assert run("helpers.age_hooks:visit_age") == hooked           # deterministic in the seed
    with pytest.raises(ValueError, match="expected"):
        run("helpers.age_hooks:wrong_shape", seed=5)
    with pytest.raises(ValueError, match="age_hook must be"):
        run("no_colon", seed=6)


# -- All of Us-like -------------------------------------------------------------------------------

MEAS = [{"name": "height_like", "source": "trait:y", "concept_id": "9000001",
         "unit_concept_id": "9000002"},
        {"name": "other_like", "source": "trait:y.additive", "concept_id": "9000003"}]


@pytest.fixture(scope="module")
def aou(cohort, tmp_path_factory):
    lay = preset("aou_like", measurements=MEAS, relatedness=False,
                 missingness=Missingness(genotype_max=0.1, phenotype=0.15, sex_unknown=0.1))
    return export_cohort(cohort, tmp_path_factory.mktemp("aou") / "release", lay, seed=8)


def test_aou_file_set_and_genotype_conventions(cohort, aou):
    names = sorted(p.relative_to(aou.root).as_posix() for p in aou.files)
    assert names == sorted(["plink_bed/acaf_threshold.chr1.bed", "plink_bed/acaf_threshold.chr1.bim",
                            "plink_bed/acaf_threshold.chr1.fam", "plink_bed/acaf_threshold.chr2.bed",
                            "plink_bed/acaf_threshold.chr2.bim", "plink_bed/acaf_threshold.chr2.fam",
                            "tables/person.csv", "tables/measurement.csv"])
    s, v = _truth(aou)
    bim = _rows(aou.root / "plink_bed/acaf_threshold.chr1.bim")
    for r, k in zip(bim, [k for k, c in enumerate(v["CHROM"]) if c == "chr1"]):
        assert r[0] == "chr1" and r[1] == f"chr1:{r[3]}:{v['REF'][k]}:{v['ALT'][k]}"
        assert r[4] == v["ALT"][k]                                       # A1 = ALT
    assert all(i.isdigit() and len(i) == 7 for i in s["IID"]) and s["IID"] == s["FID"]
    n = len(s["IID"])
    x = read_bed(aou.root / "plink_bed/acaf_threshold.chr1.bed", n, len(bim)).astype(float)
    x[x == 255] = np.nan
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    gi = np.array(s["global_index"], dtype=np.int64)
    sites = np.array([v["site"][k] for k, c in enumerate(v["CHROM"]) if c == "chr1"], dtype=np.int64)
    alt = cohort.genotypes.dosages()[[pos[g] for g in gi]][:, sites].astype(float)
    ok = ~np.isnan(x)
    np.testing.assert_array_equal(alt[ok], x[ok])


def test_aou_person_table(aou):
    s, _ = _truth(aou)
    t = _table(aou.root / "tables/person.csv", ",")
    assert list(t) == ["person_id", "gender_concept_id", "sex_at_birth_concept_id", "year_of_birth",
                       "month_of_birth", "day_of_birth", "birth_datetime", "race_concept_id",
                       "ethnicity_concept_id"]
    assert t["person_id"] == s["IID"]
    written = np.array(s["sex_written"], dtype=np.int8)
    omop, sab = sex_coding("omop"), sex_coding("omop_sex_at_birth")
    np.testing.assert_array_equal(omop.decode(t["gender_concept_id"], []), written)
    np.testing.assert_array_equal(sab.decode(t["sex_at_birth_concept_id"], []), written)
    assert set(t["gender_concept_id"]) <= {"8507", "8532", "0"} and "0" in t["gender_concept_id"]
    for y, m, d, bd in zip(t["year_of_birth"], t["month_of_birth"], t["day_of_birth"],
                           t["birth_datetime"]):
        assert bd == f"{int(y):04d}-{int(m):02d}-{int(d):02d}" and 1 <= int(d) <= 28


def test_aou_measurement_table(cohort, aou):
    s, _ = _truth(aou)
    person = _table(aou.root / "tables/person.csv", ",")
    born = {p: date.fromisoformat(b) for p, b in zip(person["person_id"], person["birth_datetime"])}
    t = _table(aou.root / "tables/measurement.csv", ",")
    assert list(t) == ["measurement_id", "person_id", "measurement_concept_id", "measurement_date",
                       "measurement_datetime", "measurement_type_concept_id", "value_as_number",
                       "unit_concept_id", "measurement_source_value"]
    assert t["measurement_id"] == [str(k) for k in range(1, len(t["person_id"]) + 1)]
    assert set(t["measurement_source_value"]) == {"height_like", "other_like"}
    pos = {g: k for k, g in enumerate(cohort.idx.tolist())}
    by_iid = {i: pos[int(g)] for i, g in zip(s["IID"], s["global_index"])}
    full = {"height_like": cohort.phenotype("y"), "other_like": cohort.phenotype("y", "additive")}
    seen = {k: 0 for k in full}
    for pid, name, val, dt, concept in zip(t["person_id"], t["measurement_source_value"],
                                           t["value_as_number"], t["measurement_date"],
                                           t["measurement_concept_id"]):
        assert float(val) == full[name][by_iid[pid]] and concept == {"height_like": "9000001",
                                                                     "other_like": "9000003"}[name]
        age = (date.fromisoformat(dt) - born[pid]).days / 365.25
        assert abs(age - (2022 - born[pid].year)) < 0.01 + 1 / 365.25    # reference year 2022
        seen[name] += 1
    n_rel = sum(w == "0" for w in s["withdrawn"])
    assert all(0 < c < n_rel for c in seen.values())                  # 15% missing: no row at all
    assert set(t["unit_concept_id"]) == {"9000002", "0"}
    assert t["person_id"] == sorted(t["person_id"], key=lambda p: s["IID"].index(p))


def test_aou_relatedness_table(sampled, tmp_path):
    lay = preset("aou_like", relatedness=True)
    r = export_cohort(sampled, tmp_path / "aoul", lay, seed=3)
    t = _table(r.root / "aux/relatedness/relatedness.tsv")
    assert list(t) == ["i.s", "j.s", "kin", "ibd0", "ibd1", "ibd2"] and len(t["kin"]) > 5
    kin, i0, i1, i2 = (np.array(t[k], dtype=float) for k in ("kin", "ibd0", "ibd1", "ibd2"))
    assert (kin > 0.1).all() and kin.max() <= 0.5 + 1e-9
    np.testing.assert_allclose(i0 + i1 + i2, 1.0, atol=1e-5)
    np.testing.assert_allclose(kin, i1 / 4 + i2 / 2, atol=2e-6)
    ctx = ExportContext(sampled, lay, r.root, r.truth_root, seed=3)
    from popstatgensim.export import evidence as E

    sm = E.summary(ctx, 0.0)
    assert len(t["kin"]) == int((sm.kinship > 0.1).sum())


# -- stubs ----------------------------------------------------------------------------------------

def test_finngen_stub(cohort, tmp_path):
    lay = preset("finngen_like", traits={"HEIGHT": "trait:y"}, relatedness=False,
                 missingness=Missingness(sex_unknown=0.1, phenotype=0.1))
    r = export_cohort(cohort, tmp_path / "fin", lay, seed=2)
    s, _ = _truth(r)
    assert all(i.startswith("FG") and len(i) == 10 and i[2:].isdigit() for i in s["IID"])
    t = _table(r.root / "phenotype_1.0/data/finngen_RN_minimum_extended_1.0.txt")
    assert list(t) == ["FINNGENID", "BL_YEAR", "BL_AGE", "SEX", "APPROX_BIRTH_DATE", "HEIGHT"]
    assert set(t["SEX"]) == {"male", "female", "NA"} and set(t["BL_YEAR"]) == {"2015"}
    for a, bd in zip(t["BL_AGE"], t["APPROX_BIRTH_DATE"]):
        assert int(a) == 2015 - int(bd[:4])
    cov = _table(r.root / "analysis_covariates/finngen_RN_cov_1.0.txt")
    assert list(cov) == ["FINNGENID"] + [f"PC{k}" for k in range(1, 11)]
    pytest.importorskip("pgenlib")
    assert (r.root / "genotypes/finngen_chr1.pgen").exists()


def test_finngen_stub_kinship(sampled, tmp_path):
    r = export_cohort(sampled, tmp_path / "fink", preset("finngen_like"), seed=3)
    k = _rows(r.root / "kinship_1.0/data/finngen_RN.kin0")
    assert k[0] == ["FID1", "ID1", "FID2", "ID2", "N_SNP", "HetHet", "IBS0", "Kinship"] and len(k) > 5


def test_estonia_stub(cohort, tmp_path):
    r = export_cohort(cohort, tmp_path / "est", "estonia_like", seed=2)
    t = _table(r.root / "phenotypes/phenotypes.tsv")
    assert list(t) == ["ID", "SEX", "YEAR_OF_BIRTH", "AGE"]
    assert all(len(i) == 8 for i in t["ID"]) and set(t["SEX"]) <= {"1", "2", "0"}
    assert (r.root / "genotypes/estbb_chr1.bed").exists()


def test_every_preset_runs_on_the_small_cohort(cohort, tmp_path):
    for name in preset_names():
        lay = preset(name)
        if name in ("finngen_like", "aou_like", "ukb_like"):
            lay = preset(name, relatedness=False)
        r = export_cohort(cohort, tmp_path / name, lay, seed=1)
        assert r.files and (r.truth_root / "export.json").exists()
        assert [c["status"] for c in r.manifest["conventions"]] == \
            [c.status for c in PRESETS[name].conventions]


def test_docs_match_the_conventions():
    """docs/architecture/export_presets.md shows exactly what conventions() says."""
    from pathlib import Path

    from popstatgensim.export.presets import conventions_markdown

    doc = (Path(__file__).resolve().parents[2] / "docs/architecture/export_presets.md").read_text()
    for name in preset_names():
        assert conventions_markdown(name) in doc, f"{name}: regenerate the docs table"
