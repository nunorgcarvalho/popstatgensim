"""The export bundle: a cohort's genotypes, phenotypes and truth for simmgr and external pipelines.

``export_bundle(cohort, path)`` writes one directory::

    <path>/
      bundle.json          what the bundle is: format and versions, the id scheme, counts, the
                           cohort's generations, the traits, the IBD settings, and the size and
                           SHA-256 of every file
      genotypes/           PLINK 2 file sets (genotype_format="pgen", the default), one per
                           chromosome (chr<code>.pgen/.pvar/.psam, code = chromosome index + 1),
                           or genotypes.pgen/.pvar/.psam with by_chromosome=False;
                           genotype_format="bed" writes PLINK 1 .bed/.bim/.fam instead and
                           "both" writes the two side by side (allele A = ALT = A1 in both,
                           see io.plink2); each file set has a <stem>.counted.tsv (site id
                           and allele A, no header) for plink2 --export-allele
      samples.tsv          FID IID PAT MAT SEX generation deme (every known parent; the .fam
                           names only parents that are exported too, see io.ids)
      phenotype.tsv        FID IID <trait> ...        (observed values; NA when undefined)
      components.tsv       FID IID <trait>.<component> ...   (every stored component)
      variants.tsv         id site chrom pos cm ref_freq freq maf typed beta_<trait>.<component> ...
      ibd_pairs.tsv        ID1 ID2 kinship relatedness ibd1 ibd2 shared_cm pedigree_kinship
                           relationship rel_class degree
      ascertainment.json   the ascertainment record of the draw (design, digest, counts), and
      ascertainment.md     its card; only for a cohort drawn by a design (counts, no individuals);
                           with person=True also ascertainment.tsv (FID IID ascertained_by)
      truth.json           {"truth": Truth.to_dict() of the cohort, "spec": the population spec,
                            "population": ..., "cohort": ...}
      population/          the saved population (Population.save), with save_population=True

Ids are those of `popstatgensim.io.ids` everywhere (the ``.fam``, every table, ``ibd_pairs.tsv``),
and site names ``s<index>`` match the ``.bim``, `SumStats.to_ldsc` and `GRM` exports.

Columns
-------
``variants.tsv`` (one row per exported site, in ``.bim`` order): ``id`` (``s<site>``), ``site``
(global index), ``chrom`` (code as in the ``.bim``), ``pos`` (bp), ``cm``, ``ref_freq`` (the
population's reference frequency p0 of allele ``A``, the founder model's root (ancestral)
frequency used to center genetic values), ``freq`` (in-sample frequency of ``A`` in the cohort), ``maf``
(in-sample), ``typed`` (1/0, the ``typed=`` subset), and ``beta_<trait>.<component>``: the true
per-allele effect of allele ``A`` of every genetic component of the exported traits (0 at
non-causal sites; dominance and parental components as defined in design section 7.1).

``ibd_pairs.tsv`` (one row per cohort pair whose realized IBD kinship exceeds
``ibd_min_kinship``; ``ID1 <= ID2`` as strings, rows sorted): ``kinship`` (realized kinship
since the founders, from the transmission records), ``relatedness`` (2 x kinship),
``ibd1``/``ibd2`` (genome proportions), ``shared_cm`` (cM in IBD1 or IBD2), ``pedigree_kinship``
(expected, from the pedigree), ``relationship`` (the parameter-free label of
`Pedigree.relate`, e.g. ``full siblings``, ``parent-offspring``, ``first cousins``, for pairs
with pedigree kinship >= ``label_min_kinship``; NA otherwise), ``degree`` (round(-log2(2 x
pedigree kinship)), NA when 0) and ``rel_class`` (``FS``, ``PO``, ``deg1`` (another first-degree
pair), ``deg2``, ``deg3``, ``fine_deg`` for degrees 4-11, NA otherwise). Populations kept in a
dense store have no transmission-record IBD: their pairs are those with pedigree kinship above
the threshold and the realized columns are NA.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np

from ..core.errors import require
from ..genome.store import genome_resolution
from . import _json
from .ids import DEFAULT_PREFIX, individual_ids, sample_table
from .plink import write_bed, write_bim, write_fam
from .plink2 import write_counted, write_pgen_file, write_psam, write_pvar
from .tables import write_table

__all__ = ["BUNDLE_FORMAT", "BUNDLE_VERSION", "export_bundle", "ibd_pairs", "variant_table"]

BUNDLE_FORMAT = "popstatgensim.bundle"
BUNDLE_VERSION = 1

_MAX_FINE_DEGREE = 11

#: genotype_format -> (manifest format, file suffixes in the order written)
_GENOTYPE_FORMATS = {"pgen": ("plink2-pgen", (".pgen", ".pvar", ".psam", ".counted.tsv")),
                     "bed": ("plink1-bed", (".bed", ".bim", ".fam", ".counted.tsv")),
                     "both": ("both", (".pgen", ".pvar", ".psam", ".bed", ".bim", ".fam",
                                       ".counted.tsv"))}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _traits(pop, traits) -> list[str]:
    names = list(pop.architecture.spec.trait_names)
    if traits is None:
        return names
    if isinstance(traits, str):
        traits = [traits]
    unknown = [t for t in traits if t not in names]
    if unknown:
        raise KeyError(f"no trait {unknown}; traits: {names}")
    return list(traits)


def _typed(view, typed) -> np.ndarray:
    if typed is None:
        return np.ones(view.m, dtype=bool)
    a = np.asarray(typed)
    if a.dtype == bool:
        if a.shape != (view.m,):
            raise ValueError(f"a boolean typed mask needs one entry per exported site ({view.m})")
        return a
    sites = np.asarray(a, dtype=np.int64).reshape(-1)
    if not np.isin(sites, view.sites).all():
        raise ValueError("typed sites must be among the exported sites")
    return np.isin(view.sites, sites)


def variant_table(cohort, view, freq, traits, typed=None) -> dict[str, np.ndarray]:
    """The columns of ``variants.tsv`` for ``view``'s sites (``freq``: in-sample frequencies)."""
    pop = cohort.pop
    mp = pop.map
    s = view.sites
    cols: dict[str, np.ndarray] = {
        "id": np.array([f"s{i}" for i in s.tolist()], dtype=str),
        "site": s, "chrom": np.asarray(mp.chrom)[s].astype(np.int64) + 1,
        "pos": np.asarray(mp.pos_bp)[s], "cm": np.asarray(mp.pos_cm)[s],
        "ref_freq": np.asarray(pop.p0)[s], "freq": freq, "maf": np.minimum(freq, 1.0 - freq),
        "typed": _typed(view, typed).astype(np.int64),
    }
    arch = pop.architecture
    for lab in arch.genetic_labels:
        if lab.split(".", 1)[0] not in traits:
            continue
        sites, b = arch.effects(lab)
        beta = np.zeros(view.m)
        pos = np.searchsorted(s, sites)
        ok = (pos < s.size) & (s[np.minimum(pos, s.size - 1)] == sites)
        beta[pos[ok]] = b[ok]
        cols[f"beta_{lab}"] = beta
    return cols


def _degree(pk: np.ndarray) -> np.ndarray:
    out = np.full(pk.shape, -1, dtype=np.int64)
    pos = pk > 0
    out[pos] = np.maximum(1, np.rint(-np.log2(2.0 * pk[pos]))).astype(np.int64)
    return out


def _rel_class(label: str, degree: int) -> str:
    if degree == 1:
        return {"full siblings": "FS", "parent-offspring": "PO"}.get(label, "deg1")
    if degree == 2:
        return "deg2"
    if degree == 3:
        return "deg3"
    if 4 <= degree <= _MAX_FINE_DEGREE:
        return "fine_deg"
    return "NA"


def ibd_pairs(cohort, *, min_kinship: float = 0.0, label_min_kinship: float = 2.0**-5,
              id_prefix: str = DEFAULT_PREFIX) -> dict[str, np.ndarray]:
    """The columns of ``ibd_pairs.tsv`` (see the module notes), rows canonical and sorted."""
    pop, idx = cohort.pop, cohort.idx
    realized = hasattr(pop.genome, "ibd_sharing")
    # pedigree kinship of every pair from the sparse (Henderson) matrix: one vectorized pass,
    # where Pedigree.kinship per pair recurses through the pedigree for each one
    ped_phi = cohort.pedigree_kinship().tocsr()
    if realized:
        from ..genome.ibd import ibd_sharing_all

        mos = pop.genome.ibd_mosaics(idx)
        r, s, kin, ibd1, ibd2, cm = ibd_sharing_all(pop.genome.map, mos, min_kinship=min_kinship)
    else:
        phi = ped_phi.tocoo()
        keep = (phi.row < phi.col) & (phi.data > min_kinship)
        r, s = phi.row[keep], phi.col[keep]
        nan = np.full(r.size, np.nan)
        kin, ibd1, ibd2, cm = nan, nan.copy(), nan.copy(), nan.copy()
    a, b = idx[r], idx[s]
    k = a.size
    ped = pop.pedigree
    pk = np.asarray(ped_phi[r, s], dtype=np.float64).reshape(-1) if k else np.zeros(0)
    deg = _degree(pk)
    labels = np.full(k, "NA", dtype=object)
    todo = np.flatnonzero(pk >= label_min_kinship)
    if todo.size:
        labels[todo] = ped.relate_labels(a[todo], b[todo])
    cls = np.array([_rel_class(lab, d) for lab, d in zip(labels.tolist(), deg.tolist())],
                   dtype=object)
    id_a, id_b = individual_ids(a, id_prefix), individual_ids(b, id_prefix)
    swap = id_a > id_b
    id1, id2 = np.where(swap, id_b, id_a), np.where(swap, id_a, id_b)
    order = np.lexsort((id2, id1)) if k else np.zeros(0, dtype=np.int64)
    deg_out = np.where(deg > 0, deg.astype(str), "NA") if k else np.zeros(0, dtype=str)
    cols = {"ID1": id1, "ID2": id2, "kinship": kin, "relatedness": 2.0 * kin, "ibd1": ibd1,
            "ibd2": ibd2, "shared_cm": cm, "pedigree_kinship": pk,
            "relationship": labels.astype(str) if k else np.zeros(0, dtype=str),
            "rel_class": cls.astype(str) if k else np.zeros(0, dtype=str), "degree": deg_out}
    return {name: np.asarray(c)[order] for name, c in cols.items()}


def _write_columns(path: Path, cols: dict[str, np.ndarray]) -> None:
    def fmt(c):
        c = np.asarray(c)
        if c.dtype.kind == "f":
            return [repr(v) if math.isfinite(v) else "NA" for v in c.tolist()]
        return [str(v) for v in c.tolist()]

    names = list(cols)
    data = [fmt(c) for c in cols.values()]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(names) + "\n")
        for row in zip(*data):
            fh.write("\t".join(row) + "\n")


def _spec_or_none(pop):
    from ..core.errors import SpecError

    try:
        return pop.spec()
    except SpecError:
        return None


def export_bundle(cohort, path, traits=None, *, sites=None, id_prefix: str = DEFAULT_PREFIX,
                  fid="sibship", by_chromosome: bool = True, genotype_format: str = "pgen",
                  typed=None,
                  ibd_min_kinship: float = 0.0, label_min_kinship: float = 2.0**-5,
                  relatives=(), save_population: bool = False, overwrite: bool = False,
                  block_size: int | None = None, person: bool = False) -> dict:
    """Write the export bundle of ``cohort`` to the directory ``path`` (see the module notes).

    Parameters
    ----------
    cohort : Cohort
    path : path
        The bundle directory (written to a temporary sibling first, then renamed).
    traits : str or list of str, optional
        Traits whose phenotypes, components and effects are exported (default all).
    sites : optional
        Global site indices to export (default all); the truth effects cover these sites.
    id_prefix, fid : see `popstatgensim.io.ids`
    by_chromosome : bool
        One genotype file set per chromosome (default, the layout simmgr indexes) or one in all.
    genotype_format : {"pgen", "bed", "both"}
        ``"pgen"`` (default): PLINK 2 ``.pgen/.pvar/.psam`` (needs ``pgenlib``, extra
        ``export``); ``"bed"``: PLINK 1 ``.bed/.bim/.fam``; ``"both"``: both. The allele
        orientation is the same in every format (`popstatgensim.io.plink2`).
    typed : bool mask over the exported sites or global site indices, optional
        The ``typed`` column of ``variants.tsv`` (default all 1): the subset a downstream SNP
        GRM is built on, while every site stays exported.
    ibd_min_kinship : float
        ``ibd_pairs.tsv`` keeps pairs with realized kinship strictly above this (default 0:
        every pair sharing any IBD segment since the founders). Raise it for large deep
        pedigrees, where most pairs share some short segment.
    label_min_kinship : float
        Pairs with pedigree kinship at least this get a relationship label (default 2^-5,
        down to half first cousins and first cousins once removed).
    relatives : sequence of str
        Relationship classes whose pair correlations go into the truth (`Cohort.truth`).
    save_population : bool
        Also save the population itself under ``population/``.
    overwrite : bool
        Replace an existing bundle at ``path``.
    block_size : int, optional
        Sites per streamed genotype block.
    person : bool
        A cohort drawn by an ascertainment design has its record written next to the cohort
        (``ascertainment.json`` and the card ``ascertainment.md``, counts only). ``person=True``
        also writes ``ascertainment.tsv`` (``FID IID ascertained_by``: the stage that included
        each sample), when the cohort's members are those of the draw.

    Returns
    -------
    dict
        The bundle manifest (also written to ``bundle.json``).
    """
    if genotype_format not in _GENOTYPE_FORMATS:
        raise ValueError(f"genotype_format must be one of {sorted(_GENOTYPE_FORMATS)}, "
                         f"got {genotype_format!r}")
    if genotype_format != "bed":
        require("pgenlib", "export")
    pop = cohort.pop
    traits = _traits(pop, traits)
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
        if any(path.iterdir()) and not (path / "bundle.json").is_file():
            raise FileExistsError(f"{path} is a non-empty directory that is not an export "
                                  "bundle; refusing to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        view = cohort.view(sites)
        table = sample_table(pop, cohort.idx, id_prefix, fid)            # .fam: exported parents
        every = sample_table(pop, cohort.idx, id_prefix, fid, "all")     # samples.tsv: all
        files: list[str] = []

        # genotypes, streamed
        fmt, suffixes = _GENOTYPE_FORMATS[genotype_format]
        geno = tmp / "genotypes"
        geno.mkdir()
        chrom = np.asarray(pop.map.chrom)[view.sites]
        bounds = view.chrom_bounds if by_chromosome else np.array([0, view.m])
        freq = np.empty(view.m)
        for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            v = view if (lo, hi) == (0, view.m) else view.subset(sites=slice(lo, hi))
            stem = f"chr{int(chrom[lo]) + 1}" if by_chromosome else "genotypes"
            if genotype_format in ("pgen", "both"):
                freq[lo:hi] = write_pgen_file(v, geno / f"{stem}.pgen", block_size=block_size)
                write_pvar(v, geno / f"{stem}.pvar")
                write_psam(table, geno / f"{stem}.psam")
            if genotype_format in ("bed", "both"):
                freq[lo:hi] = write_bed(v, geno / f"{stem}.bed", block_size=block_size)
                write_bim(v, geno / f"{stem}.bim")
                write_fam(table, geno / f"{stem}.fam")
            write_counted(v, geno / f"{stem}.counted.tsv")
            files += [f"genotypes/{stem}{ext}" for ext in suffixes]

        # samples and values
        ind = pop.individuals
        write_table(tmp / "samples.tsv", table["FID"], table["IID"],
                    {"PAT": every["PAT"], "MAT": every["MAT"], "SEX": table["SEX"],
                     "generation": np.asarray(ind.generation)[cohort.idx],
                     "deme": np.asarray(ind.deme)[cohort.idx]})
        files.append("samples.tsv")
        vals = pop.values
        pheno = {t: cohort.phenotype(t) for t in traits if vals.has(t, None)}
        comps = {f"{t}.{c}": cohort.phenotype(t, c) for t in traits if t in vals.traits()
                 for c in vals.components(t)}
        if pheno:
            write_table(tmp / "phenotype.tsv", table["FID"], table["IID"], pheno)
            files.append("phenotype.tsv")
        if comps:
            write_table(tmp / "components.tsv", table["FID"], table["IID"], comps)
            files.append("components.tsv")

        # per-site truth
        _write_columns(tmp / "variants.tsv", variant_table(cohort, view, freq, traits, typed))
        files.append("variants.tsv")

        # pairs
        pairs = ibd_pairs(cohort, min_kinship=ibd_min_kinship,
                          label_min_kinship=label_min_kinship, id_prefix=id_prefix)
        _write_columns(tmp / "ibd_pairs.tsv", pairs)
        files.append("ibd_pairs.tsv")

        # the ascertainment record of the draw, if the cohort has one
        from ..export.ascertainment import member_stage_names, write_ascertainment

        asc = [p.name for p in write_ascertainment(cohort, tmp)]
        files += asc
        if asc and person:
            names = member_stage_names(cohort)
            if names is not None:
                write_table(tmp / "ascertainment.tsv", table["FID"], table["IID"],
                            {"ascertained_by": names})
                files.append("ascertainment.tsv")

        # truth
        truth = cohort.truth(relatives=relatives).to_dict() if traits else None
        info = {
            "seed": pop.seed, "n_generations": pop.n_generations,
            "generation_sizes": ind.generation_sizes.tolist(), "n_sites": pop.map.n_sites,
            "storage": pop.storage, "genome_resolution": genome_resolution(pop.genome),
            "traits": list(pop.architecture.spec.trait_names),
        }
        coh = {"n": cohort.n, "generations": cohort.generations, "m": view.m,
               "m_typed": int(_typed(view, typed).sum()), "traits": traits}
        (tmp / "truth.json").write_text(
            _json.dumps({"truth": truth, "spec": _spec_or_none(pop), "population": info,
                         "cohort": coh}, "truth", indent=1), encoding="utf-8")
        files.append("truth.json")

        if save_population:
            pop.save(tmp / "population")

        listing = {f: {"bytes": (tmp / f).stat().st_size, "sha256": _file_sha256(tmp / f)}
                   for f in files}
        manifest = {
            "format": BUNDLE_FORMAT, "format_version": BUNDLE_VERSION,
            "popstatgensim": _version(), "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "ids": {"prefix": id_prefix, "iid": "<prefix><global index>",
                    "fid": fid if isinstance(fid, str) else "given",
                    "sex": "1 male, 2 female"},
            "alleles": {"a1": "A", "a2": "C", "counted": "A"},
            "n": cohort.n, "m": view.m, "m_typed": coh["m_typed"],
            "generations": cohort.generations, "traits": traits,
            "genotypes": {"dir": "genotypes", "format": fmt,
                          "by_chromosome": bool(by_chromosome),
                          "chr_values": sorted({int(c) + 1 for c in np.unique(chrom).tolist()})
                          if by_chromosome else None,
                          "file_prefix": "chr" if by_chromosome else "genotypes",
                          "file_suffix": suffixes[0],
                          "file_suffixes": list(suffixes)},
            "ibd": {"source": "transmission records" if hasattr(pop.genome, "ibd_sharing")
                    else "pedigree", "min_kinship": ibd_min_kinship,
                    "label_min_kinship": label_min_kinship, "n_pairs": int(pairs["ID1"].size)},
            "population": "population" if save_population else None,
            "files": listing,
        }
        if asc:         # only a cohort drawn by a design: other bundles keep their manifest
            manifest["ascertainment"] = cohort.ascertainment.digest
        (tmp / "bundle.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        if path.exists():
            old = path.with_name(f".{path.name}.old-{os.getpid()}")
            os.rename(path, old)
            os.rename(tmp, path)
            shutil.rmtree(old)
        else:
            os.rename(tmp, path)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


def _version() -> str:
    from .. import __version__

    return __version__
