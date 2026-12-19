"""End-to-end statistical checks of the orchestrator at small size.

Each check uses a fixed seed and a tolerance of about five standard errors of the quantity
tested (estimated from the sampling variance at these sizes), so a correct implementation fails
it for well under one seed in 10^6.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, rich_arch, same_population

import popstatgensim as psg


def _var_A(pop, g):
    return pop.truth(pop.individuals.generation_slice(g)).var_A["y"]


def test_random_mating_keeps_the_genic_variance():
    """Var(A) stays at Σ 2 p0 (1 - p0) b² = 1 (genic calibration). Per generation the realized
    variance scatters around it by about sqrt(2/N) plus the LD of a finite sample (about 3% in
    total at N = 4000); the mean over five generations is tested at 15%."""
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=1.0, n_causal=1000), psg.Noise(var=1.0))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(1000),
                         founders=psg.founders.Independent(n=4000), traits=arch, seed=2).run(5)
    genic = pop.truth().genic_var_A["y"]
    assert genic == pytest.approx(1.0, rel=1e-9)
    va = np.array([_var_A(pop, g) for g in range(1, 6)])
    assert abs(va.mean() - genic) < 0.15
    assert va.max() < 1.25            # far below the AM rise tested next (~ +35%)


def test_assortative_mating_raises_var_A_towards_the_equilibrium():
    """Phenotypic AM at r = 0.5 on y = A + E (h2_0 = 0.5, 1000 unlinked causal sites): the mate
    correlation is r and Var(A_t)/Var(A_0) follows `theory.am_trajectory` (1.31-1.36 in
    generations 4-6, equilibrium 1.41). Across seeds the generation 4-6 mean scatters by about
    0.05; the tolerance is 0.25, while random mating stays at 1."""
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=1000), psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(1000),
                         founders=psg.founders.Independent(n=4000), traits=arch,
                         mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.5)), seed=3)
    pop.run(6)
    t0 = pop.truth(pop.individuals.generation_slice(0))
    h2_0 = t0.var_A["y"] / t0.var_y["y"]
    traj = psg.theory.am_trajectory(h2_0, 0.5, 6)
    ratio = np.array([_var_A(pop, g) for g in range(7)]) / t0.var_A["y"]
    pred = traj.VA / traj.VA[0]
    assert abs(ratio[4:].mean() - pred[4:].mean()) < 0.25
    assert ratio[4:].mean() > 1.15 and np.all(np.diff(ratio[:4]) > 0)
    y, u = pop.values.get("y"), pop.unions
    r = [np.corrcoef(y[u.mother[u.generation == g]], y[u.father[u.generation == g]])[0, 1]
         for g in range(1, 7)]
    assert abs(np.mean(r) - 0.5) < 0.05          # sd of the mean about 0.007


def test_vertical_transmission_adds_its_structural_covariance():
    """y = A + c·mean(y_mother, y_father) + E. In generation 1 (founder parents, random
    mating) Cov(y_parent, y_child) - Cov(A_parent, A_child) = (c/2) Var(y_0) up to sampling
    noise (sd about 0.01 here; tolerance 0.05), and the VT component is exactly c times the
    parents' mean phenotype."""
    c = 0.5
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=300), psg.Transmission(source="y", coef=c),
               psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(300),
                         founders=psg.founders.Independent(n=6000), traits=arch, seed=1).run(1)
    ind = pop.individuals
    r1 = ind.generation_slice(1)
    kids = np.arange(r1.start, r1.stop)
    y, A, VT = pop.values.get("y"), pop.values.get("y", "additive"), pop.values.get("y", "transmission")
    m, f = ind.mother[kids], ind.father[kids]
    np.testing.assert_allclose(VT[kids], c * 0.5 * (y[m] + y[f]), rtol=0, atol=1e-12)
    parent, child = np.concatenate([m, f]), np.concatenate([kids, kids])

    def cov(a, b):
        return float(np.mean((a - a.mean()) * (b - b.mean())))

    excess = cov(y[parent], y[child]) - cov(A[parent], A[child])
    expected = c / 2 * float(y[ind.generation_slice(0)].var())
    assert abs(excess - expected) < 0.05
    assert excess > 0.15                          # clearly above the purely genetic 0


def test_relatives_genotype_correlations_and_exact_ibd():
    """Generation 1 of unrelated founders: siblings and parent-offspring pairs have genotype
    correlation 1/2 (GRM entry; sd of the mean about 0.003), full siblings have realized IBD
    kinship 1/4 on average (sd of the mean about 0.002 on 10 Morgans) as their pedigree
    kinship says, and parent-offspring IBD kinship is exactly 1/4."""
    pop = psg.Population(genome=psg.GenomeMap.uniform(3000, n_chrom=5, morgans=10.0),
                         founders=psg.founders.Independent(n=1000), seed=1).run(1)
    c = pop.cohort(generations=[0, 1])
    K = c.grm().K
    fs, po = c.pairs("full_siblings"), c.pairs("parent_offspring")
    assert len(fs) == 500 and len(po) == 2000
    assert abs(K[fs[:, 0], fs[:, 1]].mean() - 0.5) < 0.02
    assert abs(K[po[:, 0], po[:, 1]].mean() - 0.5) < 0.02
    ibd, ped = c.ibd_kinship(), c.pedigree_kinship()
    fs_ibd = np.asarray(ibd[fs[:, 0], fs[:, 1]]).ravel()
    assert abs(fs_ibd.mean() - 0.25) < 0.01 and fs_ibd.std() > 0.01
    np.testing.assert_allclose(np.asarray(ped[fs[:, 0], fs[:, 1]]).ravel(), 0.25)
    np.testing.assert_allclose(np.asarray(ibd[po[:, 0], po[:, 1]]).ravel(), 0.25, atol=1e-12)


def test_structure_persists_and_stratifies_a_gwas():
    """Four islands without migration: F_ST does not decay, and a Group(by="deme") effect
    inflates the GWAS by the amount stratification theory gives for the realized deme means,
    E[chi²] - 1 = N · 2 F · V_b / (k · Var y) (V_b the variance of the k deme means; observed
    0.95-0.98 of it across seeds, tolerance 30%), which deme indicator covariates remove."""
    k, n = 4, 500
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.05, n_causal=100), psg.Group(by="deme", var=0.5),
               psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.uniform(3000, n_chrom=3, morgans=3.0),
                         founders=psg.founders.Structured.islands(k, n=n, fst=0.05), traits=arch,
                         structure=psg.Structure.islands(k, n=n, m=0.0), seed=1).run(3)
    ind = pop.individuals

    def fst(g):
        r = ind.generation_slice(g)
        idx, d = np.arange(r.start, r.stop), ind.deme[r]
        p = [pop.genome.allele_freq(idx[d == j]) for j in range(k)]
        # every member of each deme: population frequencies, so no finite-sample term
        return np.mean([psg.theory.fst(p[a], p[b], "hudson")
                        for a in range(k) for b in range(a + 1, k)])

    f = [fst(g) for g in range(4)]
    assert f[0] == pytest.approx(0.05, abs=0.01)
    assert min(f[1:]) > f[0] - 0.005             # drift only adds differentiation
    c = pop.cohort()
    y, d = c.phenotype("y"), c.attr("deme")
    Vb = np.array([y[d == j].mean() for j in range(k)]).var()
    predicted = 1 + c.n * 2 * f[-1] * Vb / (k * y.var())
    raw = np.nanmean(c.gwas("y").z ** 2)
    adjusted = np.nanmean(c.gwas("y", covariates="deme").z ** 2)
    assert predicted > 5
    assert raw == pytest.approx(predicted, rel=0.3)
    assert adjusted < 1.3


def test_mosaic_and_dense_storage_give_identical_populations():
    """Same seed, linked map, traits that drive mating: bit-identical tables, values, genomes."""
    def build(storage):
        pop = psg.Population(genome=psg.GenomeMap.uniform(800, n_chrom=3, morgans=3.0),
                             founders=psg.founders.Structured.islands(2, n=150, fst=0.05),
                             traits=rich_arch(),
                             mating=psg.Mating(assortment=psg.Assortment(on="edu", r=0.4)),
                             structure=psg.Structure.islands(2, n=150, m=0.05), seed=9,
                             storage=storage,
                                 storage_options=({"keep_last": None} if storage == "dense"
                                                  else {"crossover_draw": "stream"}))   # dense draws the stream
        return pop.run(3)

    mosaic, dense = build("mosaic"), build("dense")
    assert type(mosaic.genome).__name__ == "MosaicStore" and type(dense.genome).__name__ == "DenseStore"
    same_population(mosaic, dense)


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_greml_on_a_cohort_recovers_h2():
    """population -> cohort -> greml(cohort, trait): the SNP heritability of unrelated founders
    agrees with the truth Var(A)/Var(y) within 4 standard errors."""
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=2000), psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.uniform(5000, n_chrom=5, morgans=5.0),
                         founders=psg.founders.Independent(n=2000), traits=arch, seed=2)
    res = psg.estimators.greml(pop.cohort(generation=0), "y")
    est, se = res.params["h2[snp]"]
    assert res.truth["h2[snp]"] == pytest.approx(pop.truth().h2["y"])
    assert abs(est - res.truth["h2[snp]"]) < 4 * se and se < 0.1
    rows = {name: z for name, _, _, _, z in res.compare()}
    assert set(rows) == {"h2", "var[snp]", "h2[snp]"}
