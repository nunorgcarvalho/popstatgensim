"""Analysis of simulated populations against analytic expectations (structured founders).

* `founder_ibd`: expected IBD by length band between demes of a coalescent history, from
  msprime's coalescence rates (Palamara et al. 2012), and F_ST between demes.
* `region_ancestry`: founder region shares carried down the pedigree, and expected place
  statistics from per-place sums of the shares.
* `cell_ibd`: IBD by birth cell on a population grid (the 20 km real-target statistics).

See ``docs/architecture/founder_ibd_analytic.md``. Submodules import msprime only when used.
"""
