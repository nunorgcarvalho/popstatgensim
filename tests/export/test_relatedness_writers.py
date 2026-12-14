"""KING, IBD-segment and relationship-truth writers (export/king.py, ibd.py, relatives.py) on a
cohort recruited by a sampling design, with birth years."""

from __future__ import annotations

import csv
import gzip
import json

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import SamplingDesign, sample_cohort
from popstatgensim.cohort import relatedness as R
from popstatgensim.export import BUILTIN, IdScheme, Layout, Output, VariantScheme, export_cohort
from popstatgensim.export.king import kinship_threshold
from popstatgensim.population import assign_birth_years

KIN0 = ["FID1", "ID1", "FID2", "ID2", "N_SNP", "HetHet", "IBS0", "Kinship"]
SEG = ["FID1", "ID1", "FID2", "ID2", "IBD1Seg", "IBD2Seg", "PropIBD", "InfType"]
SEGMENTS = ["FID1", "ID1", "FID2", "ID2", "IBDType", "Chr", "StartMB", "StopMB", "StartSNP",
            "StopSNP", "", "N_SNP", "Length"]


def _rows(path, sep="\t", opener=open):
    with opener(path, "rt", newline="") as fh:
        return list(csv.reader(fh, delimiter=sep))


def _layout(**kw):
    return Layout(name="ped", variants=VariantScheme(bim_a1="minor"),
                  missingness=psg.export.Missingness(genotype_max=0.05), outputs=(
        Output(writer="plink1", path="geno"),
        Output(writer="table", path="ukb.csv", sex_coding="ukb",
               options={"columns": {"eid": "iid", "31-0.0": "sex", "34-0.0": "year_of_birth"},
                        "sep": ","}),
        Output(writer="king.kin0", path="king/king.kin0", options={"max_degree": 3}),
        Output(writer="king.seg", path="king/king.seg", options={"pair_min_mb": 8.0}),
        Output(writer="king.segments", path="king/king.segments.gz",
               options={"pair_min_mb": 8.0}),
        Output(writer="hapibd.ibd", path="ibd/chr{chrom}.ibd.gz", options={"min_cm": 3.0}),
        Output(writer="ibd.segments", path="ibd/segments.tsv", options={"min_cm": 3.0}),
        Output(writer="ibd.segments", path="ibd/states.tsv",
               options={"min_cm": 3.0, "level": "state"}),
        Output(writer="relatives.truth", path="relatives"),
    ), **kw)


@pytest.fixture(scope="module")
def sampled():
    pop = psg.Population(genome=psg.GenomeMap.human_like(3000, n_chrom=3),
                         founders=psg.founders.Independent(n=300), seed=6, storage="mosaic")
    pop.run(5)
    assign_birth_years(pop)
    return sample_cohort(pop, SamplingDesign.sparse_all_ages(fraction=0.3, enrich=0.5))


@pytest.fixture(scope="module")
def exported(sampled, tmp_path_factory):
    root = tmp_path_factory.mktemp("rel") / "release"
    return export_cohort(sampled.cohort, root, _layout(), seed=3)


def test_writers_are_built_in():
    for name in ("king.kin0", "king.seg", "king.segments", "hapibd.ibd", "ibd.segments",
                 "relatives.truth"):
        assert name in BUILTIN


def test_release_tree_has_kings_formats_and_no_truth(exported):
    root, truth = exported.root, exported.truth_root
    kin0 = _rows(root / "king/king.kin0")
    assert kin0[0] == KIN0 and len(kin0) > 10
    seg = _rows(root / "king/king.seg")
    assert seg[0] == SEG and len(seg) > 10
    segs = _rows(root / "king/king.segments.gz", opener=gzip.open)
    assert segs[0] == SEGMENTS and all(len(r) == 12 for r in segs[1:])
    assert {r[4] for r in segs[1:]} <= {"IBD1", "IBD2"}
    # 4 decimals, as KING prints
    assert all(len(r[7].split(".")[1]) == 4 for r in kin0[1:])
    hap = _rows(root / "ibd/chr1.ibd.gz", opener=gzip.open)
    assert hap and all(len(r) == 8 and r[1] in "12" and r[3] in "12" and r[4] == "1"
                       for r in hap)
    assert all(float(r[7]) >= 3.0 for r in hap)
    names = {p.relative_to(root).as_posix() for p in exported.files}
    assert not any("relatives" in n or "profile" in n for n in names)
    assert (truth / "relatives.pairs.tsv").exists() and (truth / "relatives.pedigree.tsv").exists()
    prof = json.loads((truth / "evidence_profile.json").read_text())
    assert prof["king/king.kin0"]["profile"] == "king_kin"
    assert prof["king/king.kin0"]["max_degree"] == 3
    assert prof["king/king.seg"]["pair_min_mb"] == 8.0
    assert set(prof) >= {"king/king.segments.gz", "ibd/chr2.ibd.gz", "ibd/segments.tsv"}
    man = json.loads((truth / "export.json").read_text())
    assert {f["path"] for f in man["files"] if f["truth"]} >= {
        "relatives.pairs.tsv", "relatives.pedigree.tsv", "evidence_profile.json"}


def test_kin0_values_are_kings_estimator_on_the_released_genotypes(exported, sampled):
    from popstatgensim.export import ExportContext

    ctx = ExportContext(sampled.cohort, _layout(), exported.root, exported.truth_root, seed=3)
    rows = _rows(exported.root / "king/king.kin0")[1:]
    pos = {iid: k for k, iid in enumerate(ctx.samples.iid.tolist())}
    pi = np.array([pos[r[1]] for r in rows])
    pj = np.array([pos[r[3]] for r in rows])
    km = R.king_moments((g for _, g in ctx.genotype_blocks()), pi, pj)
    np.testing.assert_allclose([float(r[7]) for r in rows], km["Kinship"], atol=5e-5)
    np.testing.assert_array_equal([int(r[4]) for r in rows], km["N_SNP"])
    assert (km["N_SNP"] < ctx.m).any()                  # missing calls are honored
    assert min(float(r[7]) for r in rows) > kinship_threshold(3)
    assert all(pi < pj)                                 # sample order, earlier first


def test_truth_pairs_cover_the_evidence_with_correct_types(exported, sampled):
    truth = _rows(exported.truth_root / "relatives.pairs.tsv")
    head, body = truth[0], truth[1:]
    assert head[:6] == ["ID1", "ID2", "type", "label", "u", "v"]
    col = {k: n for n, k in enumerate(head)}
    tpairs = {(r[0], r[1]): r for r in body}
    # every pair of every evidence file has its truth
    for r in _rows(exported.root / "king/king.kin0")[1:] + _rows(exported.root / "king/king.seg")[1:]:
        assert (r[1], r[3]) in tpairs
    # every parent-offspring pair of the cohort is there, oriented from ID1
    s = exported.truth_root / "samples.tsv"
    smp = _rows(s)
    gi = {r[1]: int(r[3]) for r in smp[1:]}
    ped = sampled.cohort.pop.pedigree
    for (a, b), r in tpairs.items():
        if r[col["label"]] == "PO":
            par, child = (gi[a], gi[b]) if r[col["type"]] == "u0v1a1" else (gi[b], gi[a])
            assert par in (ped.mother[child], ped.father[child])
    po = sampled.cohort.pairs("parent_offspring")
    assert sum(r[col["label"]] == "PO" for r in body) >= 0.9 * len(po)
    # realized kinship of parent-offspring is 1/4 (more where the small population is inbred)
    k = np.array([float(r[col["kinship_realized"]]) for r in body if r[col["label"]] == "PO"])
    assert np.median(k) == pytest.approx(0.25) and np.mean(np.abs(k - 0.25) < 0.02) > 0.95
    # KING's degree calls on exact segments agree with the truth for close relatives
    seg = {(r[1], r[3]): r[7] for r in _rows(exported.root / "king/king.seg")[1:]}
    fs = [p for p, r in tpairs.items() if r[col["label"]] == "FS" and p in seg]
    assert fs and np.mean([seg[p] == "FS" for p in fs]) > 0.85


def test_truth_pedigree_and_birth_years(exported, sampled):
    ped = _rows(exported.truth_root / "relatives.pedigree.tsv")
    head, body = ped[0], ped[1:]
    assert head == ["id", "father", "mother", "sex", "birth_year", "generation", "sampled",
                    "global_index"]
    ids = {r[0] for r in body}
    assert all(r[1] in ids or r[1] == "0" for r in body)
    assert sum(r[6] == "1" for r in body) == sampled.cohort.n
    assert all(r[0].startswith("~") for r in body if r[6] == "0")
    # the released year of birth is the floor of the simulated one, inside the design window
    ukb = _rows(exported.root / "ukb.csv", sep=",")
    yob = {r[0]: int(r[2]) for r in ukb[1:]}
    by = {r[0]: float(r[4]) for r in body if r[6] == "1"}
    assert all(yob[k] == int(np.floor(by[k])) for k in yob)
    assert 1925 <= min(yob.values()) and max(yob.values()) <= 1997


def test_segment_tables_and_determinism(exported, sampled, tmp_path):
    hap = _rows(exported.root / "ibd/segments.tsv")
    assert hap[0] == ["id1", "hap1", "id2", "hap2", "chrom", "start_bp", "end_bp", "start_cm",
                      "end_cm", "ibd_type", "p_ibd"]
    assert all(r[0] <= r[2] for r in hap[1:])           # order="string"
    assert all(r[9] == "NA" and r[1] in "12" for r in hap[1:])
    st = _rows(exported.root / "ibd/states.tsv")
    assert all(r[1] == "NA" and r[9] in ("1", "2") for r in st[1:])
    again = export_cohort(sampled.cohort, tmp_path / "again", _layout(), seed=3)
    for p in exported.files:
        rel = p.relative_to(exported.root)
        assert (again.root / rel).read_bytes() == p.read_bytes(), rel
    for name in ("relatives.pairs.tsv", "relatives.pedigree.tsv", "evidence_profile.json"):
        assert (again.truth_root / name).read_bytes() == (exported.truth_root / name).read_bytes()


def test_kin0_rejects_family_fids_and_all_pairs_mode(sampled, tmp_path):
    lay = Layout(name="x", ids=IdScheme(fid="family"),
                 outputs=(Output(writer="king.kin0", path="k.kin0"),))
    with pytest.raises(NotImplementedError, match="fid='iid'"):
        export_cohort(sampled.cohort, tmp_path / "a", lay, seed=1)
    small = sampled.cohort.subset(slice(0, 40))
    lay = Layout(name="x", outputs=(Output(writer="king.kin0", path="k.kin0",
                                           options={"max_degree": None, "candidates": "all"}),))
    res = export_cohort(small, tmp_path / "b", lay, seed=1)
    assert len(_rows(res.root / "k.kin0")) == 1 + 40 * 39 // 2
    lay = Layout(name="x", outputs=(Output(writer="king.kin0", path="k.kin0",
                                           options={"max_degree": None}),))
    with pytest.raises(ValueError, match="candidates='all'"):
        export_cohort(small, tmp_path / "c", lay, seed=1)
