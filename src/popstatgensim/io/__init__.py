"""Persistence and export (design section 3).

- `save_population` / `load_population` (also ``pop.save(path)`` / ``Population.load(path)``):
  a population as explicit arrays and a JSON manifest, never pickles (`io.population`).
- `write_plink`: PLINK 1 ``.bed/.bim/.fam`` streamed from `GenotypeView.packed_bed`
  (`io.plink`).
- `write_pgen`: PLINK 2 ``.pgen/.pvar/.psam`` (needs ``pgenlib``, extra ``export``), the
  bundle's default genotype format (`io.plink2`; the allele orientation is documented there).
- `write_phenotypes`, `write_covariates`, `write_grm`: ``FID IID value ...`` tables and GCTA
  GRMs (`io.tables`).
- `load_genetic_maps` / `read_genetic_map`: published genetic maps (sex-averaged or
  sex-specific, e.g. Bherer et al. 2017) as a `GenomeMap` (`io.genetic_map`).
- `export_bundle`: genotypes, phenotypes, per-site truth, IBD pairs and the truth record of a
  cohort, for simmgr and external pipelines (`io.bundle`).

Every export uses the same ids (`io.ids`): IID ``"<prefix><global index>"``, FID by sibship.
To write a cohort the way a real data release looks (its ids, codings, naming and
missingness, with the truth kept apart), use `popstatgensim.export` instead.
"""

from .bundle import export_bundle, ibd_pairs, variant_table
from .genetic_map import load_genetic_maps, read_genetic_map
from .ids import family_ids, individual_ids, sample_table
from .plink import write_plink
from .plink2 import write_pgen
from .population import load_population, read_manifest, save_population
from .tables import write_covariates, write_grm, write_phenotypes, write_table

__all__ = ["save_population", "load_population", "read_manifest", "write_plink", "write_pgen",
           "write_phenotypes", "write_covariates", "write_grm", "write_table", "export_bundle",
           "ibd_pairs", "variant_table", "individual_ids", "family_ids", "sample_table",
           "load_genetic_maps", "read_genetic_map"]
