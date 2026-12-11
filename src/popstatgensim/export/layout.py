"""Target-layout configuration: what a real data release looks like, as a JSON round-trippable spec.

A `Layout` says which files to write and how they are named (`Output`), how samples are
identified (`IdScheme`), how variants are named and oriented (`VariantScheme`), how much is
missing (`Missingness`) and the missing-value codes (`MissingCodes`). It holds no data and no
identifiers: everything it describes is generated from the simulated cohort and the export seed.

Path templates are relative to the export root. ``{chrom}`` expands to the chromosome label of
the layout (``1`` or ``chr1``) for writers that accept it, once per chromosome; multi-file
writers (PLINK) append their own extensions to the expanded path.
"""

from __future__ import annotations

from typing import Any, Literal

from ..core.spec import Spec, field
from .coding import MissingCodes, SexCoding, sex_coding
from .phasing import PhaseErrors

__all__ = ["IdScheme", "VariantScheme", "Missingness", "Output", "Layout"]


def _id_token(v: str, what: str, *, allow_empty: bool) -> None:
    if not v and not allow_empty:
        raise ValueError(f"{what} must be non-empty")
    if any(ch.isspace() for ch in v) or "_" in v or "," in v:
        raise ValueError(f"{what} {v!r} must not contain whitespace, '_' or ','")
    if v.startswith("-"):
        raise ValueError(f"{what} {v!r} must not start with '-' (negative ids mark withdrawn "
                         f"samples)")


class IdScheme(Spec):
    """How exported samples are identified.

    Parameters
    ----------
    style : {"eid", "prefixed"}
        ``"eid"``: every IID is a random distinct positive integer with exactly ``digits``
        digits, in no relation to the simulation's indices (UK Biobank style); ``"prefixed"``:
        ``<prefix><k>`` with ``k`` a random distinct integer from 1.
    prefix : str
        Prepended to every IID (required for ``"prefixed"``). No ``_`` (pipelines split
        ``FID_IID`` at the first ``_``), whitespace or ``,``, and no leading ``-``.
    digits : int
        Digits of an ``"eid"`` IID.
    fid : {"iid", "family", "zero"}
        ``"iid"``: FID = IID (UK Biobank releases); ``"family"``: one random id
        ``<family_prefix><k>`` per pedigree among the exported samples (connected through
        exported parents); ``"zero"``: FID ``0`` for everyone.
    family_prefix : str
        Prefix of ``"family"`` FIDs.
    pad : int
        Zero-pad the numeric part of every IID to this many digits (``"prefixed"`` style only;
        0: no padding), e.g. ``prefix="FG", pad=8`` gives ``FG00000042``.
    withdrawn : int
        Number of exported samples, chosen at random, that appear in genotype files under
        negative placeholder ids (``-1``, ``-2``, ... as both FID and IID) and in no table, as
        UK Biobank marks withdrawn participants.
    """

    style: Literal["eid", "prefixed"] = "eid"
    prefix: str = ""
    digits: int = 7
    fid: Literal["iid", "family", "zero"] = "iid"
    family_prefix: str = "F"
    pad: int = 0
    withdrawn: int = 0

    def validate(self) -> None:
        _id_token(self.prefix, "prefix", allow_empty=self.style == "eid")
        _id_token(self.family_prefix, "family_prefix", allow_empty=False)
        if not 1 <= self.digits <= 18:
            raise ValueError(f"digits must be in 1..18, got {self.digits}")
        if not 0 <= self.pad <= 18:
            raise ValueError(f"pad must be in 0..18, got {self.pad}")
        if self.pad and self.style != "prefixed":
            raise ValueError("pad applies to the 'prefixed' id style only")
        if self.withdrawn < 0:
            raise ValueError(f"withdrawn must be >= 0, got {self.withdrawn}")


class VariantScheme(Spec):
    """How exported variants are named and oriented.

    The simulator's dosage (copies of its allele ``"A"``, the effect allele of every simulated
    effect) is always written as the **ALT** allele, the counted allele of PLINK 2.

    Parameters
    ----------
    id_style : {"rsid", "chr:pos:ref:alt", "chr:pos", "chr_pos_ref_alt"}
        ``"rsid"``: random distinct ``rs<integer>`` ids; the others are built from the
        chromosome label, base-pair position and alleles.
    chrom_style : {"number", "chr"}
        Chromosome labels ``1`` or ``chr1`` (in genotype files, ids and segment tables).
    alleles : {"random", "AC"}
        ``"random"``: REF/ALT letters drawn per site from the ordered pairs of distinct bases;
        ``"AC"``: REF ``C``, ALT ``A`` everywhere (the package's native labels).
    exclude_ambiguous : bool
        With ``alleles="random"``, never draw the strand-ambiguous pairs A/T and C/G.
    bim_a1 : {"alt", "minor"}
        The allele a ``.bim`` names in its A1 column (the allele its ``.bed`` counts):
        ``"alt"`` as ``plink2 --make-bed`` writes, or ``"minor"`` (in-sample) as PLINK 1.9 does.
    bim_cm : {"zero", "map"}
        The ``.bim`` centimorgan column: ``0`` (as in most releases) or the simulated map.
    """

    id_style: Literal["rsid", "chr:pos:ref:alt", "chr:pos", "chr_pos_ref_alt"] = "rsid"
    chrom_style: Literal["number", "chr"] = "number"
    alleles: Literal["random", "AC"] = "random"
    exclude_ambiguous: bool = False
    bim_a1: Literal["alt", "minor"] = "alt"
    bim_cm: Literal["zero", "map"] = "zero"


class Missingness(Spec):
    """How much is missing, drawn reproducibly from the export seed.

    Parameters
    ----------
    genotype_max : float
        Each variant gets a missing-call rate drawn Uniform(0, ``genotype_max``); each call is
        then missing independently with that probability. Real array data after QC has rates
        up to about 0.1.
    genotype_fraction : float
        Fraction of variants that have any missing calls (the rest have rate 0).
    genotype_fail : int
        Number of variants (chosen at random) given a rate Uniform(``fail_rate``, 2 x
        ``fail_rate``) instead, so missingness QC has something to remove.
    fail_rate : float
        The missingness QC threshold the ``genotype_fail`` variants exceed.
    phenotype : float
        Probability that a trait value in a sample table is missing.
    covariate : float
        Probability that a covariate value (age, birth year, PCs, attributes) is missing.
    sex_unknown : float
        Fraction of samples, chosen at random, whose sex is unknown in every file.
    """

    genotype_max: float = 0.0
    genotype_fraction: float = 1.0
    genotype_fail: int = 0
    fail_rate: float = 0.1
    phenotype: float = 0.0
    covariate: float = 0.0
    sex_unknown: float = 0.0

    def validate(self) -> None:
        for name in ("genotype_max", "genotype_fraction", "fail_rate", "phenotype", "covariate",
                     "sex_unknown"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        if self.genotype_fail < 0:
            raise ValueError(f"genotype_fail must be >= 0, got {self.genotype_fail}")
        if self.genotype_fail and not 0.0 < self.fail_rate <= 0.5:
            raise ValueError(f"fail_rate must be in (0, 0.5] when genotype_fail > 0, "
                             f"got {self.fail_rate}")


class Output(Spec):
    """One file (or file set) of a layout.

    Parameters
    ----------
    writer : str
        A built-in writer name (see `popstatgensim.export.writers.BUILTIN`) or
        ``"package.module:function"`` for a writer defined elsewhere.
    path : str
        Path template relative to the export root (or, for a truth writer, to the truth root).
    sex_coding : str, dict, SexCoding or None
        Required by writers whose files carry sex in a configurable coding; a writer whose
        format fixes the coding (PLINK) accepts only that coding; a writer that writes no sex
        rejects any.
    options : dict
        Writer-specific options (plain JSON).
    """

    writer: str
    path: str
    sex_coding: SexCoding | str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.writer:
            raise ValueError("writer must be non-empty")
        if not self.path or self.path.startswith("/") or ".." in self.path.split("/"):
            raise ValueError(f"path {self.path!r} must be a non-empty relative path inside "
                             f"the export root")
        if self.sex_coding is not None:
            sex_coding(self.sex_coding)          # a known name or a valid coding

    @property
    def coding(self) -> SexCoding | None:
        """The resolved `SexCoding` (None when not set)."""
        return None if self.sex_coding is None else sex_coding(self.sex_coding)


class Layout(Spec):
    """A target layout: the files of a release and the conventions they follow.

    Parameters
    ----------
    name : str
        A label recorded in the export manifest.
    outputs : tuple of Output
        The files to write, in order.
    ids, variants, missingness, missing, phase_errors
        See `IdScheme`, `VariantScheme`, `Missingness`, `MissingCodes` and `PhaseErrors` (phasing errors of phased haplotype outputs, off by default).
    birth_years : (int, int)
        Year-of-birth window of the cohort's latest generation for the export's own synthetic
        years (see `popstatgensim.export.samples.birth_years`); unused when the population
        has drawn birth years (`popstatgensim.population.assign_birth_years`).
    """

    name: str
    outputs: tuple[Output, ...] = ()
    ids: IdScheme = field(default_factory=IdScheme)
    variants: VariantScheme = field(default_factory=VariantScheme)
    missingness: Missingness = field(default_factory=Missingness)
    missing: MissingCodes = field(default_factory=MissingCodes)
    phase_errors: PhaseErrors = field(default_factory=PhaseErrors)
    birth_years: tuple[int, int] = (1937, 1970)

    def validate(self) -> None:
        paths = [o.path for o in self.outputs]
        dup = sorted({p for p in paths if paths.count(p) > 1})
        if dup:
            raise ValueError(f"outputs share paths {dup}")
        lo, hi = self.birth_years
        if lo > hi:
            raise ValueError(f"birth_years must be (first, last), got {self.birth_years}")
