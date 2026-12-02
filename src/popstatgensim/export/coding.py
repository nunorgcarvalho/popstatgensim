"""Value codings that differ between targets: sex codes and missing-value codes.

Sex is the dangerous one. PLINK ``.fam``/``.psam`` files code 1 = male, 2 = female, 0 = unknown;
UK Biobank-style phenotype tables code 1 = male, 0 = female and have no unknown code (an unknown
sex is a missing value). Writing a PLINK unknown ``0`` into a UKB-coded table silently makes the
person female. So:

* every output that writes sex names its `SexCoding` explicitly (`Output.sex_coding`); there is
  no default coding;
* inside the exporter sex is held as int8 ``1`` = male, ``0`` = female, ``-1`` = unknown
  (`UNKNOWN_SEX`), the package's own coding plus an explicit unknown;
* `SexCoding.encode` writes an unknown sex as the coding's ``unknown`` code, or, when the coding
  has none, as the table's missing value; it refuses a missing value that equals a valid code, so
  an unknown can never come out as ``"0"`` = female (UKB) or ``"2"`` = female (PLINK);
* `SexCoding.decode` reads codes back and raises on anything it does not recognize rather than
  guessing.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..core.spec import Spec

__all__ = ["UNKNOWN_SEX", "SexCoding", "PLINK_SEX", "UKB_SEX", "OMOP_SEX", "OMOP_SAB_SEX",
           "TEXT_SEX", "LETTER_SEX", "SEX_CODINGS", "sex_coding", "MissingCodes"]

#: Exporter-internal code of an unknown sex (known sexes are the package's 0 female, 1 male).
UNKNOWN_SEX = -1


def _token(v: str, what: str) -> None:
    if not isinstance(v, str) or not v or any(ch.isspace() for ch in v) or "," in v:
        raise ValueError(f"{what} must be a non-empty string without whitespace or commas, "
                         f"got {v!r}")


class SexCoding(Spec):
    """How one target writes sex.

    Parameters
    ----------
    name : str
        A label recorded in the export manifest (``"plink"``, ``"ukb"``, ...).
    male, female : str
        The codes of the two sexes.
    unknown : str or None
        The code of an unknown sex; None when the target has no such code, in which case an
        unknown sex is written as the table's missing value.
    """

    name: str
    male: str
    female: str
    unknown: str | None = None

    def validate(self) -> None:
        _token(self.male, "male")
        _token(self.female, "female")
        if self.male == self.female:
            raise ValueError("male and female codes must differ")
        if self.unknown is not None:
            _token(self.unknown, "unknown")
            if self.unknown in (self.male, self.female):
                raise ValueError(f"the unknown code {self.unknown!r} equals a known sex code")

    def check_missing(self, missing: str) -> None:
        """Raise if ``missing`` (a table's missing value) would read as a known sex."""
        if missing in (self.male, self.female):
            raise ValueError(f"missing value {missing!r} is a valid {self.name} sex code; an "
                             f"unknown sex would be read as "
                             f"{'male' if missing == self.male else 'female'}")

    def encode(self, sex, missing: str) -> np.ndarray:
        """(n,) str codes of ``sex`` (int: 1 male, 0 female, -1 unknown).

        ``missing`` is the table's missing value, used for unknown sexes when the coding has no
        unknown code; it must not equal a valid code.
        """
        s = np.asarray(sex).reshape(-1)
        bad = ~np.isin(s, (0, 1, UNKNOWN_SEX))
        if bad.any():
            raise ValueError(f"sex values must be 1 (male), 0 (female) or {UNKNOWN_SEX} "
                             f"(unknown); got {sorted(set(s[bad].tolist()))}")
        unk = self.unknown
        if unk is None:
            self.check_missing(missing)
            unk = missing
        out = np.full(s.shape, unk, dtype=object)
        out[s == 1] = self.male
        out[s == 0] = self.female
        return out.astype(str) if out.size else np.zeros(0, dtype=str)

    def decode(self, codes: Iterable[str], missing: Iterable[str] = ("NA", "")) -> np.ndarray:
        """(n,) int8 sex (1 male, 0 female, -1 unknown) from written codes.

        ``missing`` lists the strings read as an unknown sex (besides the ``unknown`` code).
        Any other code raises ValueError.
        """
        unknown = {*missing} | ({self.unknown} if self.unknown is not None else set())
        for v in (self.male, self.female):
            if v in unknown:
                raise ValueError(f"missing value {v!r} is a valid {self.name} sex code")
        lookup = {self.male: 1, self.female: 0, **{u: UNKNOWN_SEX for u in unknown}}
        codes = [str(c).strip() for c in codes]
        bad = sorted({c for c in codes if c not in lookup})
        if bad:
            raise ValueError(f"unrecognized {self.name} sex codes {bad[:5]}")
        return np.array([lookup[c] for c in codes], dtype=np.int8)


#: PLINK ``.fam`` / ``.psam``: 1 male, 2 female, 0 unknown.
PLINK_SEX = SexCoding(name="plink", male="1", female="2", unknown="0")
#: UK Biobank field 31 style: 1 male, 0 female, unknown = missing value.
UKB_SEX = SexCoding(name="ukb", male="1", female="0", unknown=None)

#: OMOP ``person.gender_concept_id`` as in All of Us tables: standard concepts 8507 male, 8532
#: female (OMOP standard vocabulary); ``0`` is OMOP's "no matching concept" for an unknown sex.
OMOP_SEX = SexCoding(name="omop", male="8507", female="8532", unknown="0")
#: OMOP sex-at-birth concepts as All of Us shows them (recalled; unverified placeholder).
OMOP_SAB_SEX = SexCoding(name="omop_sex_at_birth", male="45880669", female="45878463",
                         unknown="0")
#: Spelled-out sex as in FinnGen's phenotype files ("male"/"female"; unknown = missing value).
TEXT_SEX = SexCoding(name="text", male="male", female="female", unknown=None)
#: UK Biobank sample-QC file style ``M``/``F`` (unverified placeholder; unknown = missing value).
LETTER_SEX = SexCoding(name="letter", male="M", female="F", unknown=None)
SEX_CODINGS = {"plink": PLINK_SEX, "ukb": UKB_SEX, "omop": OMOP_SEX,
               "omop_sex_at_birth": OMOP_SAB_SEX, "text": TEXT_SEX, "letter": LETTER_SEX}


def sex_coding(value) -> SexCoding:
    """A `SexCoding` from a name in `SEX_CODINGS`, a dict, or a `SexCoding`."""
    if isinstance(value, SexCoding):
        return value
    if isinstance(value, str):
        if value not in SEX_CODINGS:
            raise ValueError(f"unknown sex coding {value!r}; known: {sorted(SEX_CODINGS)} "
                             f"(or give a SexCoding)")
        return SEX_CODINGS[value]
    if isinstance(value, dict):
        return SexCoding.from_dict(value)
    raise TypeError(f"expected a sex coding name, dict or SexCoding, got {type(value).__name__}")


class MissingCodes(Spec):
    """Missing-value codes of a target layout (writers may override per output).

    Parameters
    ----------
    table : str
        A missing value in a delimited table (phenotypes, covariates, pairs): ``"NA"`` by
        default; ``""`` (an empty field, as in UK Biobank CSVs) and ``"-9"`` are common too.
    parent : str
        An absent parent in ``.fam``/``.psam``/pedigree files (``"0"``, PLINK's code).
    fam_phenotype : str
        The phenotype column of a ``.fam`` (``"-9"``; UK Biobank releases also use ``"-9"``).
    """

    table: str = "NA"
    parent: str = "0"
    fam_phenotype: str = "-9"

    def validate(self) -> None:
        if any(ch in self.table for ch in "\t\n,"):
            raise ValueError(f"the table missing value {self.table!r} contains a delimiter")
        _token(self.parent, "parent")
        _token(self.fam_phenotype, "fam_phenotype")
