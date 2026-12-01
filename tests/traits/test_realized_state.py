"""RealizedArchitecture.state / from_state: the realized parameters without redrawing them."""

from __future__ import annotations

import numpy as np
from helpers.populations import small_population

import popstatgensim as psg
from popstatgensim.traits.engine import RealizedArchitecture


def test_state_round_trip_reproduces_evaluation():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.3, n_causal=60), psg.ParentalGenetic(var=0.1, n_causal=60),
               psg.Field(var=0.2, scale=1.0), psg.Group(by="deme", var=0.1), psg.Noise(var=0.3))
    arch.correlate("y.additive", "y.parental_genetic", r=0.4)
    pop = psg.Population(genome=psg.GenomeMap.uniform(300, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Structured.grid(2, 1, n=40, fst_by_level=[0.05]),
                         traits=arch, structure=psg.Structure.grid(2, 1, n=40, m=0.1), seed=3)
    pop.run(1)
    ra = pop.architecture
    st = ra.state()
    assert set(st) == {"spec", "p0", "coords", "effects", "fields", "frozen", "diagnostics",
                       "label_draws"}
    # spec given as a dict, arrays as plain copies: nothing is redrawn
    rb = RealizedArchitecture.from_state({**st, "spec": st["spec"].to_dict(),
                                          "effects": {k: (np.array(s), np.array(b))
                                                      for k, (s, b) in st["effects"].items()}})
    assert rb.genetic_labels == ra.genetic_labels
    for lab in ra.genetic_labels:
        for x, y in zip(ra.effects(lab), rb.effects(lab)):
            np.testing.assert_array_equal(x, y)
            assert not y.flags.writeable
    np.testing.assert_array_equal(rb.sites(), ra.sites())
    assert rb.state()["label_draws"] == st["label_draws"] and st["label_draws"]
    assert rb.frozen == ra.frozen and rb.diagnostics.keys() == ra.diagnostics.keys()
    # evaluating the next generation with either gives the same values
    from popstatgensim.traits.engine import TraitContext
    from popstatgensim.traits.values import TraitValues

    pop.run(1)
    g = pop.generation
    out = []
    for r in (ra, rb):
        vals = TraitValues(pop.individuals)
        for t in pop.values.traits():
            for c in pop.values.components(t):
                vals.set_generation(t, c, slice(0, pop.individuals.n), pop.values.get(t, c))
        ctx = TraitContext(pop.genome, pop.individuals, vals, pop.streams, pop.p0, g,
                           coords=pop.coords(g))
        r.evaluate(ctx, vals)
        out.append(vals)
    for c in pop.values.components("y"):
        np.testing.assert_array_equal(out[0].get("y", c), out[1].get("y", c))


def test_state_of_a_population_without_traits():
    pop = small_population(n=20, demes=1, structure=None)
    st = pop.architecture.state()
    rb = RealizedArchitecture.from_state(st)
    assert rb.genetic_labels == [] and rb.sites().size == 0
