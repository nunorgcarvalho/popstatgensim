"""Persistence and export (design section 3).

- `save_population` / `load_population` (also ``pop.save(path)`` / ``Population.load(path)``):
  a population as explicit arrays and a JSON manifest, never pickles (`io.population`).
- `write_plink`: PLINK 1 ``.bed/.bim/.fam`` streamed from `GenotypeView.packed_bed`
  (`io.plink`).
- `write_phenotypes`, `write_covariates`, `write_grm`: ``FID IID value ...`` tables and GCTA
  GRMs (`io.tables`).
- `export_bundle`: genotypes, phenotypes, per-site truth, IBD pairs and the truth record of a
  cohort, for simmgr and external pipelines (`io.bundle`).

Every export uses the same ids (`io.ids`): IID ``"<prefix><global index>"``, FID by sibship.
"""

from .bundle import export_bundle, ibd_pairs, variant_table
from .ids import family_ids, individual_ids, sample_table
from .plink import write_plink
from .population import load_population, read_manifest, save_population
from .tables import write_covariates, write_grm, write_phenotypes, write_table

__all__ = ["save_population", "load_population", "read_manifest", "write_plink",
           "write_phenotypes", "write_covariates", "write_grm", "write_table", "export_bundle",
           "ibd_pairs", "variant_table", "individual_ids", "family_ids", "sample_table"]
