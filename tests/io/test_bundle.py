"""export_bundle: the layout simmgr indexes, every file consistent with the population."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest
from helpers.plink_reader import read_bed, read_text
from helpers.populations import rich_arch, same_population, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.io import _json, export_bundle, individual_ids, read_manifest


def _tsv(path) -> tuple[list[str], dict[str, list[str]]]:
    rows = [line.rstrip("\n").split("\t") for line in open(path)]
    head = rows[0]
    return head, {h: [r[k] for r in rows[1:]] for k, h in enumerate(head)}


def _num(col):
    return np.array([np.nan if v == "NA" else float(v) for v in col])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pop = small_population(n=60, demes=2, sites=300, n_chrom=3, traits=rich_arch(), generations=2,
                           mating=psg.Mating(partners=psg.Partners(q=[1, 0.3])))
    c = pop.cohort(generations=[-2, -1])
    path = tmp_path_factory.mktemp("b") / "bundle"
    typed = np.arange(0, 300, 2)
    manifest = export_bundle(c, path, typed=typed, id_prefix="simB_", save_population=True,
                             genotype_format="both")
    return pop, c, path, manifest


def test_layout_and_manifest(built):
    pop, c, path, man = built
    files = sorted(os.path.relpath(os.path.join(d, f), path)
                   for d, _, fs in os.walk(path) for f in fs if "population" not in d)
    assert files == sorted(["bundle.json", "samples.tsv", "phenotype.tsv", "components.tsv",
                            "variants.tsv", "ibd_pairs.tsv", "truth.json"]
                           + [f"genotypes/chr{k}.{e}" for k in (1, 2, 3) for e in ("pgen", "pvar", "psam", "bed", "bim", "fam", "counted.tsv")])
    assert json.loads((path / "bundle.json").read_text()) == man
    assert man["genotypes"] == {"dir": "genotypes", "format": "both", "by_chromosome": True,
                                "chr_values": [1, 2, 3], "file_prefix": "chr",
                                "file_suffix": ".pgen",
                                "file_suffixes": [".pgen", ".pvar", ".psam", ".bed", ".bim", ".fam",
                                                  ".counted.tsv"]}
    assert man["n"] == c.n and man["m"] == 300 and man["m_typed"] == 150
    assert man["ids"]["prefix"] == "simB_" and man["traits"] == ["edu", "income"]
    for f, info in man["files"].items():
        data = (path / f).read_bytes()
        assert info["bytes"] == len(data) and info["sha256"] == hashlib.sha256(data).hexdigest()
    assert not [n for n in os.listdir(path.parent) if n.startswith(".")]


def test_genotypes_and_ids_are_consistent(built):
    pop, c, path, _ = built
    iid = individual_ids(c.idx, "simB_").tolist()
    chrom = np.asarray(pop.map.chrom)
    for k in (1, 2, 3):
        s = np.flatnonzero(chrom + 1 == k)
        x = read_bed(path / "genotypes" / f"chr{k}.bed", c.n, s.size)
        np.testing.assert_array_equal(x, c.view(s).dosages())
        fam = read_text(path / "genotypes" / f"chr{k}.fam")
        assert [r[1] for r in fam] == iid
    for name in ("samples.tsv", "phenotype.tsv", "components.tsv"):
        head, cols = _tsv(path / name)
        assert head[:2] == ["FID", "IID"] and cols["IID"] == iid
    head, cols = _tsv(path / "samples.tsv")
    assert head == ["FID", "IID", "PAT", "MAT", "SEX", "generation", "deme"]
    par = pop.individuals.parents_of(c.idx)
    assert cols["MAT"] == individual_ids(par[:, 0], "simB_").tolist()        # every parent
    assert [int(g) for g in cols["generation"]] == np.asarray(pop.individuals.generation)[c.idx].tolist()


def test_values_are_exact(built):
    pop, c, path, _ = built
    head, cols = _tsv(path / "phenotype.tsv")
    assert head == ["FID", "IID", "edu", "income"]
    for t in ("edu", "income"):
        np.testing.assert_array_equal(_num(cols[t]), c.phenotype(t))
    head, cols = _tsv(path / "components.tsv")
    want = [f"{t}.{k}" for t in ("edu", "income") for k in pop.values.components(t)]
    assert head[2:] == want
    for ref in want:
        t, k = ref.split(".", 1)
        np.testing.assert_array_equal(_num(cols[ref]), c.phenotype(t, k))


def test_variants_table(built):
    pop, c, path, _ = built
    head, cols = _tsv(path / "variants.tsv")
    labels = pop.architecture.genetic_labels
    assert head == ["id", "site", "chrom", "pos", "cm", "ref_freq", "freq", "maf", "typed",
                    *[f"beta_{lab}" for lab in labels]]
    assert cols["id"] == [f"s{j}" for j in range(300)]
    np.testing.assert_array_equal(_num(cols["ref_freq"]), pop.p0)
    np.testing.assert_allclose(_num(cols["freq"]), c.genotypes.freq, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(_num(cols["cm"]), pop.map.pos_cm)
    assert [int(v) for v in cols["typed"]] == [1 - j % 2 for j in range(300)]
    for lab in labels:
        sites, b = pop.architecture.effects(lab)
        beta = np.zeros(300)
        beta[sites] = b
        np.testing.assert_array_equal(_num(cols[f"beta_{lab}"]), beta)


def test_ibd_pairs(built):
    pop, c, path, man = built
    head, cols = _tsv(path / "ibd_pairs.tsv")
    assert head == ["ID1", "ID2", "kinship", "relatedness", "ibd1", "ibd2", "shared_cm",
                    "pedigree_kinship", "relationship", "rel_class", "degree"]
    id1, id2 = cols["ID1"], cols["ID2"]
    assert all(a < b for a, b in zip(id1, id2))
    assert list(zip(id1, id2)) == sorted(zip(id1, id2))
    # exactly the pairs with nonzero realized kinship
    K = c.ibd_kinship().tocoo()
    up = (K.row < K.col) & (K.data > 0)
    assert len(id1) == int(up.sum()) == man["ibd"]["n_pairs"]
    pos = {s: k for k, s in enumerate(individual_ids(c.idx, "simB_").tolist())}
    a = np.array([c.idx[pos[s]] for s in id1])
    b = np.array([c.idx[pos[s]] for s in id2])
    sh = pop.genome.ibd_sharing(a, b)
    np.testing.assert_array_equal(_num(cols["kinship"]), sh.kinship)
    np.testing.assert_array_equal(_num(cols["relatedness"]), 2 * sh.kinship)
    np.testing.assert_array_equal(_num(cols["ibd2"]), sh.ibd2)
    np.testing.assert_array_equal(_num(cols["shared_cm"]), sh.shared_cm)
    np.testing.assert_array_equal(_num(cols["pedigree_kinship"]), pop.pedigree.kinship(a, b))
    # parent-offspring pairs are labelled and classed
    par = pop.individuals.parents_of(b)
    po = (par == a[:, None]).any(axis=1) | (pop.individuals.parents_of(a) == b[:, None]).any(axis=1)
    assert po.any()
    rel = np.array(cols["relationship"])
    assert set(rel[po]) == {"parent-offspring"}
    assert set(np.array(cols["rel_class"])[po]) == {"PO"}
    assert set(np.array(cols["degree"])[po]) == {"1"}
    fs = rel == "full siblings"
    assert fs.any() and set(np.array(cols["rel_class"])[fs]) == {"FS"}
    pk = _num(cols["pedigree_kinship"])
    assert set(rel[pk < 2.0**-5]) <= {"NA"}


def test_truth_and_population(built):
    pop, c, path, _ = built
    t = _json.loads((path / "truth.json").read_text())
    assert t["spec"] == json.loads(json.dumps(pop.spec()))
    assert _json.dumps(t["truth"]) == _json.dumps(c.truth().to_dict())
    assert t["cohort"]["generations"] == c.generations and t["cohort"]["m_typed"] == 150
    q = psg.Population.load(path / "population")
    same_population(pop, q)
    assert read_manifest(path / "population")["seed"] == pop.seed


def test_single_file_dense_store_and_overwrite(tmp_path):
    pop = small_population(n=40, demes=1, structure=None, storage="dense", sites=120,
                           traits=simple_arch(n_causal=30), generations=1)
    c = pop.cohort()
    path = tmp_path / "b"
    man = export_bundle(c, path, by_chromosome=False, traits="y", genotype_format="bed")
    assert man["genotypes"]["format"] == "plink1-bed" and man["genotypes"]["file_suffix"] == ".bed"
    assert man["genotypes"]["file_prefix"] == "genotypes" and man["genotypes"]["chr_values"] is None
    x = read_bed(path / "genotypes" / "genotypes.bed", c.n, 120)
    np.testing.assert_array_equal(x, c.genotypes.dosages())
    assert man["ibd"]["source"] == "pedigree"
    head, cols = _tsv(path / "ibd_pairs.tsv")
    assert set(cols["kinship"]) <= {"NA"} and len(cols["ID1"]) == man["ibd"]["n_pairs"]
    with pytest.raises(FileExistsError, match="overwrite"):
        export_bundle(c, path)
    export_bundle(c, path, overwrite=True, ibd_min_kinship=0.2)
    other = tmp_path / "other"
    other.mkdir()
    (other / "x").write_text("x")
    with pytest.raises(FileExistsError, match="not an export bundle"):
        export_bundle(c, other, overwrite=True)
    with pytest.raises(KeyError):
        export_bundle(c, tmp_path / "c", traits=["nope"])


def test_population_without_traits(tmp_path):
    pop = small_population(n=30, demes=1, structure=None, sites=80, generations=1)
    man = export_bundle(pop.cohort(), tmp_path / "b")
    assert man["traits"] == [] and "phenotype.tsv" not in man["files"]
    assert _json.loads((tmp_path / "b" / "truth.json").read_text())["truth"] is None
    head, _ = _tsv(tmp_path / "b" / "variants.tsv")
    assert head == ["id", "site", "chrom", "pos", "cm", "ref_freq", "freq", "maf", "typed"]
