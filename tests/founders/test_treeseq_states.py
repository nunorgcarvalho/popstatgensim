"""Tree sequences with a site whose ancestral state is "1" are refused (audit batch 5, #18):
`site_counts` counts derived alleles while the decoder reads state "1", so such a site's
frequency came out as 1 - p."""

from __future__ import annotations

import numpy as np
import pytest

msprime = pytest.importorskip("msprime")
tskit = pytest.importorskip("tskit")

from popstatgensim.founders.treeseq import site_counts  # noqa: E402


def _ts():
    ts = msprime.sim_ancestry(8, sequence_length=1e4, recombination_rate=0, random_seed=1)
    return msprime.sim_mutations(ts, rate=1e-3, model=msprime.BinaryMutationModel(), random_seed=2)


def test_binary_sites_are_counted():
    ts = _ts()
    assert ts.num_sites > 0
    G = ts.genotype_matrix()
    np.testing.assert_array_equal(site_counts(ts, ts.samples()), G.sum(axis=1))


def test_ancestral_state_one_is_refused():
    tables = _ts().dump_tables()
    sites = tables.sites
    state = np.asarray(sites.ancestral_state).copy()
    state[0] = ord("1")
    sites.set_columns(position=sites.position, ancestral_state=state,
                      ancestral_state_offset=sites.ancestral_state_offset,
                      metadata=sites.metadata, metadata_offset=sites.metadata_offset)
    muts = tables.mutations
    ds = np.asarray(muts.derived_state).copy()
    ds[np.asarray(muts.site) == 0] = ord("0")
    muts.set_columns(site=muts.site, node=muts.node, time=muts.time, derived_state=ds,
                     derived_state_offset=muts.derived_state_offset, parent=muts.parent,
                     metadata=muts.metadata, metadata_offset=muts.metadata_offset)
    ts = tables.tree_sequence()
    with pytest.raises(ValueError, match="ancestral state"):
        site_counts(ts, ts.samples())
