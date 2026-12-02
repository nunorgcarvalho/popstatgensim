"""Per-biobank layout presets: a simulated cohort exported in the shape of a biobank's release.

``preset("ukb_like", ...)`` returns a `Layout` (pass it to `export_cohort`, or pass the name
itself for the defaults). Presets are built **only from public documentation** of each release's
formats (file types, naming, id schemes, codings, table shapes); they contain no real release
identifiers (application ids, participant counts, dates) and no real values. Every convention a
preset sets is listed by ``conventions(name)`` with a status:

``"public"``
    confirmed in a public documentation page that was read while the preset was written;
``"h2est"``
    taken from the conventions note of the user's own real-data project (read from its code and
    configs, no data file opened), where the user has real data on that biobank;
``"placeholder"``
    **unverified placeholder**: recalled, inferred, or chosen so the export runs. Correct these
    against a real release before relying on them; they are the reason a preset's name ends in
    ``_like``. Placeholders about simulation noise (missingness rates, cohort size) are marked
    ``"placeholder"`` too.

Exports made from a preset record its conventions in the manifest (``conventions``).

Priority order (D-0053b): ``ukb_like`` (built and tested), ``aou_like`` (built, tested),
``finngen_like`` and ``estonia_like`` (stubs: the files the existing writers can produce, almost
every convention a placeholder). Not built for any preset: BGEN/VCF imputed genotypes,
per-variant info files (UK Biobank's ``mfi``), ancestry predictions, repeat visits.

The **reference year** (default per preset) fixes ages: everyone is measured in that year, so
``age = reference_year - year_of_birth``. ``age_hook`` replaces that with a per-individual age at
measurement (`popstatgensim.export.ages`); no preset ships a hook beyond the default.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

from .layout import IdScheme, Layout, Missingness, Output, VariantScheme

__all__ = ["Convention", "Preset", "PRESETS", "preset", "preset_names", "conventions",
           "conventions_markdown", "ukb_like", "aou_like", "finngen_like", "estonia_like"]

STATUSES = ("public", "h2est", "placeholder")


@dataclass(frozen=True)
class Convention:
    """One convention of a preset: what it is, the value used, and how well it is known."""

    item: str
    value: str
    status: str
    source: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Preset:
    name: str
    summary: str
    build: Callable[..., Layout]
    conventions: tuple[Convention, ...]


def _c(item: str, value: str, status: str, source: str = "") -> Convention:
    return Convention(item, value, status, source)


def _traits(traits: Mapping[str, str] | None) -> dict:
    return dict(traits or {})


def _pc_columns(n: int, template: str) -> dict:
    return {template.format(k=k): f"pc:{k}" for k in range(1, n + 1)}


# -- UK Biobank-like --------------------------------------------------------------------------

_UKB_DOC = "UK Biobank genetic data description (public, resource 531)"

_UKB = (
    _c("genotype calls", "PLINK 1 per chromosome: ukb_cal_chr<N>_v2.bed, ukb_snp_chr<N>_v2.bim",
       "public", _UKB_DOC),
    _c(".fam", "one .fam for all chromosomes, ukb<app>_cal_v2_s<participants>.fam; its order "
       "defines the sample order of every genotype dataset", "public", _UKB_DOC),
    _c("<app>, <participants> in file names", "tokens 'A' and 'P' as in the documentation; set "
       "app= and participants= to your own (never put real ones in simulated data)", "public",
       _UKB_DOC),
    _c(".bim order and variant ids", "marker order defined by the .bim; rsid (the real "
       "release uses the Affymetrix id where there is no rsid: not simulated)", "public",
       _UKB_DOC),
    _c("sample QC file", "ukb_sqc_v2.txt, space separated, header row, rows in .fam order",
       "public", _UKB_DOC),
    _c("sample QC columns", "genotyping.array, Inferred.Gender, het.missing.outliers, "
       "putative.sex.chromosome.aneuploidy, in.kinship.table, excluded.from.kinship.inference, "
       "excess.relatives, in.white.British.ancestry.subset, used.in.pca.calculation, PC1-PC40; "
       "flags 0/1", "public", _UKB_DOC),
    _c("sample QC values", "constants for every flag (all samples white British, used in PCA, "
       "no outliers, no aneuploidy, not in the kinship table); genotyping.array UKBB; "
       "Inferred.Gender as M/F; PCs are the simulated cohort's own", "placeholder"),
    _c("relatedness file", "ukb<app>_rel_s<participants>.txt, space separated, header "
       "ID1 ID2 HetHet IBS0 Kinship (KING statistics), pairs related up to third degree",
       "public", _UKB_DOC),
    _c("relatedness numeric precision", "6 decimals", "placeholder"),
    _c("relatedness: withdrawn samples", "kept under their negative placeholders, as in the "
       ".fam", "placeholder"),
    _c(".fam sixth column", "a batch label (the documentation: 'Batch'); written as one constant "
       "label of the form Batch_b001", "placeholder", _UKB_DOC),
    _c(".bim A1/A2 orientation", "A1 = in-sample minor allele (as PLINK 1.9 writes)",
       "placeholder"),
    _c(".bim centimorgan column", "0", "placeholder"),
    _c("genome build", "GRCh37 positions (build not simulated; positions are the simulated map's)",
       "public", _UKB_DOC),
    _c("chromosome labels in the .bim", "1-22 (X, Y, XY, MT not simulated); the files are "
       "named by chromosome number", "placeholder", _UKB_DOC),
    _c("sample id", "eid: random distinct 7-digit integers; FID = IID", "h2est",
       "real_data_conventions_h2est.md section 2"),
    _c("withdrawn participants", "negative placeholder ids (-1, -2, ...) in genotype files, in no "
       "table", "h2est", "real_data_conventions_h2est.md section 2"),
    _c("withdrawn list", "headerless, one placeholder id per line", "placeholder"),
    _c("phenotype table", "CSV keyed by eid, columns '<field>-<instance>.<array>' (the "
       "showcase's column naming), empty field = missing", "h2est",
       "real_data_conventions_h2est.md section 5"),
    _c("field 31 (sex)", "1 male, 0 female, unknown = empty (never 0)", "h2est",
       "real_data_conventions_h2est.md sections 2 and 5"),
    _c("field 34 (year of birth)", "integer year", "h2est",
       "real_data_conventions_h2est.md section 5"),
    _c("field 52 (month of birth)", "integer 1-12 (days are not released)", "placeholder"),
    _c("field 21003 (age when attended assessment centre)", "integer years, instance 0 "
       "('21003-0.0'); showcase lists four instances", "public",
       "showcase data-field 21003: units years, integer"),
    _c("reference year for age", "2010 (D-0053c)", "placeholder",
       "baseline recruitment 2006-2010; 2010 as a single year is the user's choice"),
    _c("PLINK .fam/.psam sex", "1 male, 2 female, 0 unknown (PLINK's coding)", "public"),
    _c("missingness", "genotype calls up to 5% per variant; traits 2% missing", "placeholder"),
    _c("imputed data (BGEN v1.2 + .sample, mfi files)", "NOT BUILT", "public", _UKB_DOC),
)


def ukb_like(*, reference_year: int = 2010, age_hook: str | None = None,
             traits: Mapping[str, str] | None = None, n_pcs: int = 16, withdrawn: int = 0,
             relatedness: bool = True, also_pgen: bool = False, app: str = "A",
             participants: str = "P", missingness: Missingness | None = None,
             name: str = "ukb_like") -> Layout:
    """A UK Biobank-like release (see ``conventions("ukb_like")``).

    Parameters
    ----------
    reference_year : int
        Year everyone is measured (age = year - year of birth); 2010 (D-0053c).
    age_hook : str, optional
        ``"module:function"`` for per-individual ages at measurement
        (`popstatgensim.export.ages`).
    traits : mapping, optional
        Showcase column -> source for the main CSV, e.g. ``{"50-0.0": "trait:y"}``.
    n_pcs : int
        Principal components in the sample QC file (the real file has 40).
    withdrawn : int
        Samples that appear under negative placeholder ids.
    relatedness : bool
        Write the relatedness file.
    also_pgen : bool
        Also write h2est-style PLINK 2 filesets (``pgen/chr<N>``).
    app, participants : str
        Tokens in file names (``ukb<app>_cal_v2_s<participants>.fam``); keep the placeholders.
    missingness : Missingness, optional
        Replaces the default rates.
    """
    tag = f"ukb{app}"
    main = {"eid": "iid", "31-0.0": "sex", "34-0.0": "year_of_birth", "52-0.0": "month_of_birth",
            "21003-0.0": "age", **_traits(traits)}
    sqc = {"genotyping.array": "const:UKBB", "Inferred.Gender": "sex:letter",
           "het.missing.outliers": "const:0", "putative.sex.chromosome.aneuploidy": "const:0",
           "in.kinship.table": "const:0", "excluded.from.kinship.inference": "const:0",
           "excess.relatives": "const:0", "in.white.British.ancestry.subset": "const:1",
           "used.in.pca.calculation": "const:1", **_pc_columns(n_pcs, "PC{k}")}
    outs = [
        Output(writer="plink1", path="genotypes/ukb_cal_chr{chrom}_v2",
               options={"bim_path": "genotypes/ukb_snp_chr{chrom}_v2.bim",
                        "fam_path": f"genotypes/{tag}_cal_v2_s{participants}.fam",
                        "fam_phenotype": "Batch_b001"}),
        Output(writer="table", path="phenotypes/ukb_main.csv", sex_coding="ukb",
               options={"columns": main, "sep": ",", "missing": "",
                        "age_year": reference_year, "age_hook": age_hook}),
        Output(writer="table", path="genotypes/ukb_sqc_v2.txt",
               options={"columns": sqc, "sep": " ", "rows": "all"}),
    ]
    if relatedness:
        outs.append(Output(writer="ukb.rel", path=f"genotypes/{tag}_rel_s{participants}.txt"))
    if withdrawn:
        outs.append(Output(writer="sample_list", path="samples/withdrawn.csv",
                           options={"which": "withdrawn", "iid_only": True}))
    if also_pgen:
        outs.append(Output(writer="plink2", path="pgen/chr{chrom}"))
    return Layout(
        name=name, outputs=tuple(outs),
        ids=IdScheme(style="eid", digits=7, fid="iid", withdrawn=withdrawn),
        variants=VariantScheme(id_style="rsid", chrom_style="number", alleles="random",
                               bim_a1="minor", bim_cm="zero"),
        missingness=missingness or Missingness(genotype_max=0.05, genotype_fraction=0.8,
                                               phenotype=0.02),
        birth_years=(1937, 1970))


# -- All of Us-like ---------------------------------------------------------------------------

_AOU = (
    _c("phenotype tables", "OMOP CDM tables: person (person_id, gender_concept_id, year_of_birth, "
       "month_of_birth, day_of_birth, birth_datetime, race_concept_id, ethnicity_concept_id, "
       "location_id, provider_id, care_site_id, person_source_value, ...)", "public",
       "OHDSI CDM person table documentation; All of Us documents its data as OMOP"),
    _c("person table columns written", "person_id, gender_concept_id, sex_at_birth_concept_id, "
       "year_of_birth, month_of_birth, day_of_birth, birth_datetime, race_concept_id, "
       "ethnicity_concept_id (the rest not written)", "placeholder"),
    _c("gender_concept_id", "8507 male, 8532 female, 0 no matching concept (OMOP standard "
       "concepts, recalled)", "placeholder"),
    _c("sex_at_birth_concept_id", "45880669 male, 45878463 female, 0 unknown (recalled)",
       "placeholder"),
    _c("race/ethnicity concept ids", "constant 0", "placeholder"),
    _c("birth_datetime", "YYYY-MM-DD (the real format and any date shifting are unverified)",
       "placeholder"),
    _c("measurement table", "OMOP measurement: measurement_id, person_id, "
       "measurement_concept_id, measurement_date, measurement_datetime, "
       "measurement_type_concept_id, value_as_number, unit_concept_id, "
       "measurement_source_value (a subset of the CDM columns)", "placeholder"),
    _c("measurement concept ids", "supplied by the caller; none are defaulted", "placeholder"),
    _c("table file format", "CSV, empty field = missing (as a BigQuery export is usually saved)",
       "placeholder"),
    _c("person_id", "random distinct 7-digit integers; FID = IID", "placeholder"),
    _c("genotypes", "short-read WGS ACAF-threshold callset as PLINK 1.9 bed/bim/fam, "
       "per chromosome", "public",
       "All of Us support-hub article on smaller short-read WGS callsets"),
    _c("genotype file names", "acaf_threshold.chr<N>.{bed,bim,fam}", "placeholder"),
    _c("variant ids", "chr:pos:ref:alt with 'chr' prefixed chromosomes", "placeholder"),
    _c("chromosome labels", "chr1-chr22", "placeholder"),
    _c("counted allele (.bim A1)", "ALT", "placeholder"),
    _c("genome build", "GRCh38 (build not simulated)", "placeholder"),
    _c("relatedness file", "tab separated, header i.s j.s kin ibd0 ibd1 ibd2, pairs with "
       "kin > 0.1; the pairs are made by Hail pc_relate (public: AoU's best-practices page runs "
       "hl.pc_relate with 16 PCs and passes i.s/j.s to maximal_independent_set); values here "
       "are exact IBD instead", "placeholder"),
    _c("reference year for age", "2022", "placeholder"),
    _c("withdrawn samples", "none (no placeholder ids)", "placeholder"),
    _c("missingness", "genotype calls up to 2% per variant; traits 2% missing", "placeholder"),
    _c("ancestry predictions, PCs file, array data, VCF/BGEN/Hail MT", "NOT BUILT", "public"),
)


def aou_like(*, reference_year: int = 2022, age_hook: str | None = None,
             measurements: list | None = None, relatedness: bool = True,
             missingness: Missingness | None = None, name: str = "aou_like") -> Layout:
    """An All of Us-like release: OMOP ``person``/``measurement`` CSVs, PLINK 1 genotypes and a
    ``pc_relate``-style relatedness table (see ``conventions("aou_like")``).

    ``measurements`` is the ``omop.measurement`` option: a list of ``{"name", "source",
    "concept_id"}`` (nothing defaulted; concept ids are the caller's). With none, no
    measurement table is written.
    """
    person = {"person_id": "iid", "gender_concept_id": "sex:omop",
              "sex_at_birth_concept_id": "sex:omop_sex_at_birth",
              "year_of_birth": "year_of_birth", "month_of_birth": "month_of_birth",
              "day_of_birth": "day_of_birth", "birth_datetime": "birth_date",
              "race_concept_id": "const:0", "ethnicity_concept_id": "const:0"}
    outs = [
        Output(writer="plink1", path="plink_bed/acaf_threshold.{chrom}"),
        Output(writer="table", path="tables/person.csv",
               options={"columns": person, "sep": ",", "missing": ""}),
    ]
    if measurements:
        outs.append(Output(writer="omop.measurement", path="tables/measurement.csv",
                           options={"measurements": list(measurements),
                                    "reference_year": reference_year,
                                    "age_hook": age_hook}))
    if relatedness:
        outs.append(Output(writer="aou.relatedness", path="aux/relatedness/relatedness.tsv"))
    return Layout(
        name=name, outputs=tuple(outs),
        ids=IdScheme(style="eid", digits=7, fid="iid"),
        variants=VariantScheme(id_style="chr:pos:ref:alt", chrom_style="chr", alleles="random",
                               bim_a1="alt", bim_cm="zero"),
        missingness=missingness or Missingness(genotype_max=0.02, genotype_fraction=0.8,
                                               phenotype=0.02),
        birth_years=(1945, 1995))


# -- FinnGen-like (stub) ----------------------------------------------------------------------

_FIN = (
    _c("minimum extended phenotype file", "finngen_R<release>_minimum_extended_1.0.txt.gz in "
       "phenotype_1.0/data; samples in the order of the genotype files", "public",
       "FinnGen data documentation, minimum extended phenotype data"),
    _c("columns written", "FINNGENID, BL_YEAR, BL_AGE, SEX, APPROX_BIRTH_DATE, plus trait "
       "columns you name (the real file has more: height, weight, smoking, region of birth, "
       "cohort, death, follow-up)", "public", "same page lists these columns"),
    _c("SEX", "male / female / NA (spelled out)", "public", "same page"),
    _c("BL_YEAR, BL_AGE", "year of and age at DNA sample collection, years; all samples "
       "collected in the reference year here", "public", "same page; the reference year is a "
       "placeholder"),
    _c("APPROX_BIRTH_DATE", "birth date as YYYY-MM-DD, unshifted (real: randomized by 1-15 days)",
       "placeholder"),
    _c("file compression and delimiter", "plain text, tab separated (real: .txt.gz; delimiter "
       "not stated on the page)", "placeholder"),
    _c("FINNGENID", "'FG' followed by 8 zero-padded digits (documentation: format not "
       "specified)", "placeholder"),
    _c("missing value", "NA (not stated on the page)", "placeholder"),
    _c("analysis covariate file", "tab separated, FINNGENID first, then PC columns named "
       "'PC<k>' (core GWAS uses the first 10), batch and chip columns (not written), endpoints "
       "(not written)", "public",
       "FinnGen data documentation, analysis covariates; gzip-compressed there"),
    _c("kinship data", "KING .kin0 (related pairs, --related) in kinship_1.0/data; delimiter, "
       "columns and thresholds not stated on the page: KING's own .kin0 columns and a "
       "third-degree threshold are used", "placeholder",
       "FinnGen data documentation, kinship data"),
    _c("genotype files", "imputed VCF/BGEN/PLINK and chip data (documentation lists the types "
       "only); written as one PLINK 2 fileset per chromosome", "placeholder"),
    _c("variant ids, chromosome labels, build", "rsid, 1-22, build not simulated (FinnGen "
       "documents its genome build on a page not read)", "placeholder"),
    _c("reference year for age", "2015", "placeholder"),
    _c("missingness", "genotype calls up to 2% per variant; traits 2% missing", "placeholder"),
)


def finngen_like(*, release: str = "RN", reference_year: int = 2015, age_hook: str | None = None,
                 traits: Mapping[str, str] | None = None, n_pcs: int = 10,
                 relatedness: bool = True, missingness: Missingness | None = None,
                 name: str = "finngen_like") -> Layout:
    """STUB of a FinnGen-like release (nearly every convention a placeholder; see
    ``conventions("finngen_like")``). ``release`` is the ``R<number>`` token in file names; keep
    the placeholder."""
    minimum = {"FINNGENID": "iid", "BL_YEAR": f"const:{reference_year}", "BL_AGE": "age",
               "SEX": "sex:text", "APPROX_BIRTH_DATE": "birth_date", **_traits(traits)}
    cov = {"FINNGENID": "iid", **_pc_columns(n_pcs, "PC{k}")}
    outs = [
        Output(writer="plink2", path="genotypes/finngen_chr{chrom}"),
        Output(writer="table",
               path=f"phenotype_1.0/data/finngen_{release}_minimum_extended_1.0.txt",
               options={"columns": minimum, "age_year": reference_year, "age_hook": age_hook}),
        Output(writer="table", path=f"analysis_covariates/finngen_{release}_cov_1.0.txt",
               options={"columns": cov}),
    ]
    if relatedness:
        outs.append(Output(writer="king.kin0", path=f"kinship_1.0/data/finngen_{release}.kin0",
                           options={"max_degree": 3}))
    return Layout(
        name=name, outputs=tuple(outs),
        ids=IdScheme(style="prefixed", prefix="FG", pad=8, fid="iid"),
        variants=VariantScheme(id_style="rsid", chrom_style="number", alleles="random"),
        missingness=missingness or Missingness(genotype_max=0.02, genotype_fraction=0.8,
                                               phenotype=0.02),
        birth_years=(1940, 1990))


# -- Estonian Biobank-like (stub) -------------------------------------------------------------

_EST = (
    _c("genotyping", "Illumina Global Screening Array (GSAv1.0, GSAv2.0, GSAv2.0_EST); PLINK "
       "files created with GenomeStudio", "public",
       "published description of the Estonian Biobank genotyping (found by search)"),
    _c("imputation", "Estonian-specific WGS reference panel (output format not found)", "public",
       "same"),
    _c("everything else", "ids, file names, coding, phenotype table, relatedness files: no "
       "public release documentation was found; a generic PLINK 1 fileset and one "
       "tab-separated phenotype table are written", "placeholder"),
    _c("ids", "random distinct 8-digit integers, FID = IID", "placeholder"),
    _c("sex", "PLINK coding 1/2/0 in the .fam and the table", "placeholder"),
    _c("reference year for age", "2015", "placeholder"),
    _c("missingness", "genotype calls up to 2% per variant; traits 2% missing", "placeholder"),
)


def estonia_like(*, reference_year: int = 2015, age_hook: str | None = None,
                 traits: Mapping[str, str] | None = None, missingness: Missingness | None = None,
                 name: str = "estonia_like") -> Layout:
    """STUB of an Estonian Biobank-like release: every convention but the genotyping platform is
    a placeholder (see ``conventions("estonia_like")``)."""
    cols = {"ID": "iid", "SEX": "sex", "YEAR_OF_BIRTH": "year_of_birth", "AGE": "age",
            **_traits(traits)}
    return Layout(
        name=name,
        outputs=(Output(writer="plink1", path="genotypes/estbb_chr{chrom}"),
                 Output(writer="table", path="phenotypes/phenotypes.tsv", sex_coding="plink",
                        options={"columns": cols, "age_year": reference_year,
                                 "age_hook": age_hook})),
        ids=IdScheme(style="eid", digits=8, fid="iid"),
        variants=VariantScheme(id_style="rsid", chrom_style="number", alleles="random"),
        missingness=missingness or Missingness(genotype_max=0.02, genotype_fraction=0.8,
                                               phenotype=0.02),
        birth_years=(1940, 1990))


PRESETS: dict[str, Preset] = {
    "ukb_like": Preset("ukb_like", "UK Biobank-like: PLINK 1 calls, eid CSV, sample QC, KING rel",
                       ukb_like, _UKB),
    "aou_like": Preset("aou_like", "All of Us-like: OMOP person/measurement CSVs, PLINK 1, "
                       "pc_relate-style table", aou_like, _AOU),
    "finngen_like": Preset("finngen_like", "FinnGen-like stub: minimum phenotype, covariates, "
                           "kin0, PLINK 2", finngen_like, _FIN),
    "estonia_like": Preset("estonia_like", "Estonian Biobank-like stub: generic PLINK 1 and one "
                           "table", estonia_like, _EST),
}


def preset_names() -> list[str]:
    """Names of the presets, in priority order."""
    return list(PRESETS)


def preset(name: str, **options) -> Layout:
    """The `Layout` of preset ``name`` (see the preset function for its options)."""
    if name not in PRESETS:
        raise KeyError(f"no preset {name!r}; presets: {preset_names()}")
    return PRESETS[name].build(**options)


def conventions(name: str) -> tuple[Convention, ...]:
    """The conventions of preset ``name`` with their verification status."""
    if name not in PRESETS:
        raise KeyError(f"no preset {name!r}; presets: {preset_names()}")
    return PRESETS[name].conventions


def conventions_markdown(name: str) -> str:
    """The conventions of preset ``name`` as a Markdown table (what the preset docs show)."""
    rows = ["| Convention | Value used | Status | Source |", "| --- | --- | --- | --- |"]
    for c in conventions(name):
        cell = lambda t: t.replace("|", "\\|")  # noqa: E731
        rows.append(f"| {cell(c.item)} | {cell(c.value)} | {c.status} | {cell(c.source)} |")
    return "\n".join(rows) + "\n"
