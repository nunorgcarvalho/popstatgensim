"""The export skeleton: sex codings, the layout spec, the writer interface (per-sample, pairwise
and segment writers plugged in from outside the package), the context's ids, missingness and
birth years, and the truth sidecar."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from helpers.populations import small_population

from popstatgensim.core.errors import SpecError
from popstatgensim.export import (PLINK_SEX, UKB_SEX, UNKNOWN_SEX, ExportContext, IdScheme,
                                  Layout, Missingness, Output, SexCoding, VariantScheme,
                                  export_cohort, resolve_writer, sex_coding)

W = "helpers.export_writers:"


def _rows(path, sep="\t"):
    with open(path, newline="") as fh:
        return list(csv.reader(fh, delimiter=sep))


@pytest.fixture(scope="module")
def cohort():
    pop = small_population(n=40, demes=1, structure=None, sites=60, n_chrom=3, generations=2)
    return pop.cohort(generations=[1, 2])


# -- sex codings ---------------------------------------------------------------------------------

def test_sex_codings_encode_decode_and_never_cross_unknown():
    sex = np.array([1, 0, UNKNOWN_SEX, 0, 1])
    assert PLINK_SEX.encode(sex, "NA").tolist() == ["1", "2", "0", "2", "1"]
    assert UKB_SEX.encode(sex, "NA").tolist() == ["1", "0", "NA", "0", "1"]
    assert UKB_SEX.encode(sex, "").tolist() == ["1", "0", "", "0", "1"]
    for coding, miss in ((PLINK_SEX, "NA"), (UKB_SEX, "NA"), (UKB_SEX, "")):
        np.testing.assert_array_equal(coding.decode(coding.encode(sex, miss), [miss]), sex)
    # UKB has no unknown code: a missing value that is a valid code is refused, both ways
    for miss in ("0", "1"):
        with pytest.raises(ValueError, match="valid ukb sex code"):
            UKB_SEX.encode(sex, miss)
        with pytest.raises(ValueError, match="valid ukb sex code"):
            UKB_SEX.decode(["1"], [miss])
    with pytest.raises(ValueError, match="valid plink sex code"):
        PLINK_SEX.check_missing("2")
    # PLINK's unknown "0" read as UKB is female: decode never guesses, but a PLINK "2" is
    # unrecognized in UKB coding and raises
    with pytest.raises(ValueError, match="unrecognized ukb"):
        UKB_SEX.decode(PLINK_SEX.encode(sex, "NA"))
    with pytest.raises(ValueError, match="must be 1"):
        PLINK_SEX.encode([2], "NA")
    with pytest.raises(SpecError, match="equals a known"):
        SexCoding(name="bad", male="1", female="2", unknown="2")
    with pytest.raises(SpecError, match="must differ"):
        SexCoding(name="bad", male="1", female="1")
    assert sex_coding("ukb") is UKB_SEX and sex_coding(PLINK_SEX.to_dict()) == PLINK_SEX
    with pytest.raises(ValueError, match="unknown sex coding"):
        sex_coding("plink1")


# -- the layout spec -----------------------------------------------------------------------------

def test_layout_round_trips_and_validates():
    lay = Layout(name="x", ids=IdScheme(fid="family", withdrawn=3),
                 variants=VariantScheme(id_style="chr:pos:ref:alt", chrom_style="chr"),
                 missingness=Missingness(genotype_max=0.05, sex_unknown=0.1),
                 outputs=(Output(writer="demo", path="a/b.tsv", sex_coding="ukb",
                                 options={"sep": ","}),
                          Output(writer="demo", path="c.tsv", sex_coding=UKB_SEX)))
    back = Layout.from_dict(json.loads(json.dumps(lay.to_dict())))
    assert back == lay and back.outputs[0].coding is UKB_SEX and back.outputs[1].coding == UKB_SEX
    for bad in ({"ids": {"prefix": "a_b"}}, {"ids": {"prefix": "-x"}},
                {"ids": {"style": "prefixed"}}, {"missingness": {"phenotype": 1.5}},
                {"outputs": [{"writer": "w", "path": "/abs"}]},
                {"outputs": [{"writer": "w", "path": "../up"}]},
                {"outputs": [{"writer": "w", "path": "p"}, {"writer": "v", "path": "p"}]},
                {"outputs": [{"writer": "w", "path": "p", "sex_coding": "nope"}]}):
        with pytest.raises((SpecError, ValueError)):
            Layout.from_dict({"name": "x", **bad})


# -- writers and the exporter --------------------------------------------------------------------

def test_resolve_writer():
    f = resolve_writer(W + "write_demo_pairs")
    assert f.writer_info.kind == "pairs" and f.writer_info.sex is None
    with pytest.raises(KeyError, match="no writer"):
        resolve_writer("no_such_writer")
    with pytest.raises(TypeError, match="not a writer"):
        resolve_writer(W + "not_a_writer")


def test_sex_coding_rules_are_enforced(cohort, tmp_path):
    def run(out, name):
        return export_cohort(cohort, tmp_path / name, Layout(name="t", outputs=(out,)), seed=1)

    with pytest.raises(ValueError, match="writes no sex"):
        run(Output(writer=W + "write_demo_nosex", path="x.tsv", sex_coding="ukb"), "a")
    with pytest.raises(ValueError, match="fixes the sex coding 'plink'"):
        run(Output(writer=W + "write_demo_plinksex", path="x.tsv", sex_coding="ukb"), "b")
    with pytest.raises(ValueError, match="set the output's sex_coding"):
        run(Output(writer=W + "write_demo_sex", path="x.tsv"), "c")
    with pytest.raises(ValueError, match="per chromosome"):
        run(Output(writer=W + "write_demo_nosex", path="x{chrom}.tsv"), "d")
    r = run(Output(writer=W + "write_demo_plinksex", path="x.tsv"), "e")   # fixed coding given
    assert {row[1] for row in _rows(r.files[0])[1:]} <= {"1", "2"}
    assert r.manifest["files"][0]["sex_coding"] == "plink"


def test_export_pairs_segments_truth_and_determinism(cohort, tmp_path):
    lay = Layout(name="demo", ids=IdScheme(withdrawn=2),
                 variants=VariantScheme(chrom_style="chr"),
                 missingness=Missingness(sex_unknown=0.2),
                 outputs=(Output(writer=W + "write_demo_pairs", path="rel/pairs.kin0"),
                          Output(writer=W + "write_demo_segments", path="rel/{chrom}.seg"),
                          Output(writer=W + "write_demo_sex", path="sex.csv", sex_coding="ukb",
                                 options={"sep": ","})))
    r = export_cohort(cohort, tmp_path / "a", lay, seed=7)
    rel = sorted(p.relative_to(r.root).as_posix() for p in r.files)
    assert rel == ["rel/chr1.seg", "rel/chr2.seg", "rel/chr3.seg", "rel/pairs.kin0", "sex.csv"]
    assert r.truth_root == tmp_path / "a.truth"
    truth = {p.name for p in r.truth_files}
    assert truth == {"demo_pairs.tsv", "samples.tsv", "variants.tsv", "export.json"}
    assert not any((r.root / name).exists() for name in truth)    # truth never in the release
    s = {row[1]: row for row in _rows(r.truth_root / "samples.tsv")[1:]}   # by IID
    # pairs: ids as in the genotype rows, KING order (earlier file row first, rows sorted)
    pairs = _rows(r.root / "rel/pairs.kin0")
    assert pairs[0] == ["FID1", "ID1", "FID2", "ID2", "Kinship"]
    pos = {row[1]: k for k, row in enumerate(_rows(r.truth_root / "samples.tsv")[1:])}
    keys = [(pos[a[1]], pos[a[3]]) for a in pairs[1:]]
    assert all(x < y for x, y in keys) and keys == sorted(keys)
    gi = {row[1]: int(row[3]) for row in s.values()}
    tp = _rows(r.truth_root / "demo_pairs.tsv")[1:]
    assert {frozenset((gi[a[1]], gi[a[3]])) for a in pairs[1:]} == \
        {frozenset((int(a), int(b))) for a, b in tp}
    # segments: chromosome labels in the layout style, first/last variant ids of the chromosome
    v = _rows(r.truth_root / "variants.tsv")[1:]
    seg = _rows(r.root / "rel/chr2.seg")
    assert seg[0][:9] == ["FID1", "ID1", "FID2", "ID2", "Chr", "StartSNP", "StopSNP", "N_SNP",
                          "IBDType"]
    chr2 = [row[0] for row in v if row[1] == "chr2"]
    assert {(row[4], row[5], row[6], row[7]) for row in seg[1:]} == \
        {("chr2", chr2[0], chr2[-1], str(len(chr2)))}
    # sex: UKB coding with unknown as the missing value; withdrawn samples absent
    sex = _rows(r.root / "sex.csv", ",")
    assert all(s[iid][2] == "0" for iid, _ in sex[1:])                 # not withdrawn
    want = {"1": "1", "0": "0", "-1": "NA"}
    assert [x for _, x in sex[1:]] == [want[s[iid][6]] for iid, _ in sex[1:]]
    assert {x for _, x in sex[1:]} == {"0", "1", "NA"}
    # manifest
    man = json.loads((r.truth_root / "export.json").read_text())
    assert man["seed"] == 7 and Layout.from_dict(man["layout"]) == lay
    assert man["n_withdrawn"] == 2 and len(man["files"]) == len(r.files) + 3
    # same seed: byte-identical release files; another seed: different ids
    r2 = export_cohort(cohort, tmp_path / "b", lay, seed=7)
    for p, q in zip(r.files, r2.files):
        assert p.read_bytes() == q.read_bytes()
    r3 = export_cohort(cohort, tmp_path / "c", lay, seed=8)
    assert (r3.root / "sex.csv").read_bytes() != (r.root / "sex.csv").read_bytes()
    with pytest.raises(FileExistsError):
        export_cohort(cohort, tmp_path / "a", lay, seed=7)
    export_cohort(cohort, tmp_path / "a", lay, seed=7, overwrite=True)
    with pytest.raises(ValueError, match="outside"):
        export_cohort(cohort, tmp_path / "d", lay, seed=7, truth_root=tmp_path / "d" / "t")


# -- the context ---------------------------------------------------------------------------------

def test_context_ids(cohort, tmp_path):
    ctx = ExportContext(cohort, Layout(name="t", ids=IdScheme(withdrawn=3)), tmp_path / "r",
                        tmp_path / "t", seed=2)
    s = ctx.samples
    real = s.iid[~s.withdrawn]
    assert len(set(real.tolist())) == real.size and all(len(x) == 7 and x.isdigit()
                                                        and x[0] != "0" for x in real)
    assert sorted(s.iid[s.withdrawn].tolist()) == ["-1", "-2", "-3"]
    assert (s.fid == s.iid).all()
    np.testing.assert_array_equal(ctx.positions(cohort.idx[::-1]), np.arange(cohort.n)[::-1])
    with pytest.raises(KeyError):
        ctx.positions([cohort.idx.max() + 1])
    # families: connected through exported parents; prefixed style
    fam = ExportContext(cohort, Layout(name="t", ids=IdScheme(style="prefixed", prefix="S",
                                                             fid="family")),
                        tmp_path / "r", tmp_path / "t", seed=2)
    par = cohort.pop.individuals.parents_of(cohort.idx)
    for k in np.flatnonzero(fam.exported(par[:, 0])):
        assert fam.samples.fid[k] == fam.samples.fid[fam.positions([par[k, 0]])[0]]
    assert all(x.startswith("S") and x[1:].isdigit() for x in fam.samples.iid)
    assert all(x.startswith("F") for x in fam.samples.fid)
    zero = ExportContext(cohort, Layout(name="t", ids=IdScheme(fid="zero")), tmp_path / "r",
                         tmp_path / "t", seed=2)
    assert set(zero.samples.fid.tolist()) == {"0"}


def test_context_missingness_is_block_independent_and_at_the_rate(tmp_path):
    pop = small_population(n=400, demes=1, structure=None, sites=700, n_chrom=2)
    c = pop.cohort()
    miss = Missingness(genotype_max=0.1, genotype_fraction=0.5, genotype_fail=5)
    ctx = ExportContext(c, Layout(name="t", missingness=miss), tmp_path / "r", tmp_path / "t",
                        seed=4)
    rate = ctx.variants.missing_rate
    assert (rate == 0).mean() == pytest.approx(0.5, abs=0.1)
    assert (rate > 0.1).sum() == 5 and rate.max() <= 0.2
    blocks = [np.concatenate([g for _, g in ctx.genotype_blocks(block_size=w)], axis=1)
              for w in (1, 97, 700)]
    for b in blocks[1:]:
        np.testing.assert_array_equal(b, blocks[0])
    g = blocks[0]
    x = c.genotypes.dosages().astype(np.int8)
    ok = g != -9
    np.testing.assert_array_equal(g[ok], x[ok])
    # per-variant missing fraction ~ Binomial(400, rate): within 6 sd
    obs = (~ok).mean(axis=0)
    sd = np.sqrt(np.maximum(rate * (1 - rate), 1e-12) / 400)
    assert (np.abs(obs - rate) <= 6 * sd + 1e-12).all()
    sl = ctx.variants.slice_of(2)
    part = np.concatenate([g2 for _, g2 in ctx.genotype_blocks(sl, block_size=50)], axis=1)
    np.testing.assert_array_equal(part, g[:, sl])


def test_context_variants_and_birth_years(cohort, tmp_path):
    lay = Layout(name="t", variants=VariantScheme(id_style="chr:pos:ref:alt",
                                                  exclude_ambiguous=True))
    ctx = ExportContext(cohort, lay, tmp_path / "r", tmp_path / "t", seed=5)
    v = ctx.variants
    assert (v.ref != v.alt).all() and set(v.ref) | set(v.alt) <= set("ACGT")
    assert not {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")} & set(zip(v.ref, v.alt))
    assert v.id[0] == f"{v.label[0]}:{v.pos[0]}:{v.ref[0]}:{v.alt[0]}"
    for k in ctx.chromosomes():
        sl = v.slice_of(k)
        assert (np.diff(v.pos[sl]) > 0).all()
    rs = ExportContext(cohort, Layout(name="t"), tmp_path / "r", tmp_path / "t", seed=5).variants
    assert len(set(rs.id.tolist())) == rs.m and all(x.startswith("rs") for x in rs.id)
    # parents are older than their children; the latest generation is centered in the window
    yob = ctx.birth_years
    par = cohort.pop.individuals.parents_of(cohort.idx)
    for k in (0, 1):
        has = ctx.exported(par[:, k])
        assert (yob[ctx.positions(par[has, k])] <= yob[has] - 18).all()
    last = np.asarray(cohort.attr("generation")) == 2
    assert abs(yob[last].mean() - (1937 + 1970) / 2) <= 0.5


def test_context_birth_years_drawn_mixed_and_absent(tmp_path):
    """Drawn birth years are used (floored) only when every exported sample has one;
    otherwise the whole export falls back to its own synthetic years."""
    from popstatgensim.population import assign_birth_years

    pop = small_population(n=40, demes=1, structure=None, sites=60, n_chrom=3, generations=2)
    coh = pop.cohort(generations=[1, 2])
    lay = Layout(name="t")

    def years():
        return ExportContext(coh, lay, tmp_path / "r", tmp_path / "t", seed=5).birth_years

    synthetic = years()                                 # no "birth_year" attribute
    drawn = assign_birth_years(pop, store=False).year
    ind = pop.individuals
    # missing for some: drawn for generation 2 only (the column is NaN elsewhere)
    ind.add_attr("birth_year", drawn[ind.generation_slice(2)], generation=2)
    assert np.isnan(np.asarray(ind.attrs["birth_year"])[coh.idx]).any()
    np.testing.assert_array_equal(years(), synthetic)
    # NaN for some: every individual drawn, then one exported sample set to NaN
    partial = drawn.copy()
    partial[coh.idx[3]] = np.nan
    ind.add_attr("birth_year", partial)
    np.testing.assert_array_equal(years(), synthetic)
    # drawn for every exported sample: floor of the decimal years
    ind.add_attr("birth_year", drawn)
    got = years()
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, np.floor(drawn[coh.idx]).astype(np.int64))
    assert not np.array_equal(got, synthetic)
