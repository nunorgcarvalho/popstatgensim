"""Export a simulated cohort so it looks like a real data release (fake data, real formats).

Purpose: code meant for a biobank server (where LLM tools may not be used) can be written and
tested against simulated data in the same files, naming, ids, codings and missingness, then
copied over unchanged. Only formats are modeled; no real data or identifier is ever used.

This differs from `popstatgensim.io`, which writes the simulator's own conventions (ids
``<prefix><global index>``, alleles ``A``/``C``, truth beside the data). Here everything that
would not be in a real release (global indices, simulated effects, IBD truth) goes to a
**truth sidecar** outside the release-like tree.

Pieces
------
* `Layout` (`layout`): the target -- its `Output` files and path templates, `IdScheme`,
  `VariantScheme`, `Missingness`, `MissingCodes` -- as a JSON round-trippable spec.
* `SexCoding` (`coding`): sex codes are explicit per output (`PLINK_SEX` 1/2/0, `UKB_SEX`
  1/0/missing); an unknown sex is never written as a valid code of another convention.
* `writer`, `WriterInfo`, `BUILTIN` (`writers`): the writer interface modules plug into, for
  per-sample, per-variant, genotype, pairwise and segment outputs.
* `ExportContext` (`context`): ids, sexes, birth years, variant ids/alleles, missingness-applied
  genotype blocks, named random streams, the pair and segment helpers (`tables`), and the truth
  sidecar.
* `export_cohort` (`exporter`): runs a layout's outputs and writes the truth sidecar and
  manifest.

* `preset` (`presets`): per-biobank layouts (``ukb_like``, ``aou_like``, ``finngen_like``,
  ``estonia_like``) built from public documentation, each convention marked public, h2est or
  unverified placeholder (`conventions`); `ages` holds the age-at-measurement hook.

Built-in writers: PLINK 1/2 genotypes (``plink1``, ``plink2``; `plink`), per-sample tables,
pedigrees and sample lists (``table``, ``pedigree``, ``sample_list``; `sample_files`), KING
relatedness (``king.kin0``, ``king.seg``, ``king.segments``; `king`), IBD segments
(``hapibd.ibd``, ``ibd.segments``; `ibd`), the truth of relationships (``relatives.truth``;
`relatives`) and biobank-specific files (``ukb.rel``, ``aou.relatedness``, ``omop.measurement``;
`biobank`). The relatedness writers share one exact-IBD computation per export (`evidence`)
and record how each file was made in the sidecar's ``evidence_profile.json``.
"""

from .ages import ages_at_measurement, reference_year_age
from .coding import (MissingCodes, PLINK_SEX, SEX_CODINGS, SexCoding, UKB_SEX, UNKNOWN_SEX,
                     sex_coding)
from .context import MISSING_DOSAGE, ExportContext
from .exporter import ExportResult, export_cohort
from .layout import IdScheme, Layout, Missingness, Output, VariantScheme
from .phasing import PhaseErrors
from .presets import PRESETS, Convention, conventions, preset, preset_names
from .tables import pair_columns, segment_columns, write_delimited
from .writers import BUILTIN, KINDS, Writer, WriterInfo, resolve_writer, writer

__all__ = ["export_cohort", "ExportResult", "ExportContext", "Layout", "Output", "IdScheme",
           "VariantScheme", "Missingness", "MissingCodes", "SexCoding", "PLINK_SEX", "UKB_SEX",
           "SEX_CODINGS", "UNKNOWN_SEX", "sex_coding", "MISSING_DOSAGE", "writer", "Writer",
           "WriterInfo", "BUILTIN", "KINDS", "resolve_writer", "write_delimited",
           "pair_columns", "segment_columns", "preset", "preset_names", "conventions",
           "Convention", "PRESETS", "PhaseErrors", "ages_at_measurement", "reference_year_age"]
