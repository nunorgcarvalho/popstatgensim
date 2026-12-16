"""cohort.famimpute: the adapter to Falconer's fam_impute, and the simulator's truth for it."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.cohort import Cohort, famimpute as F, matrix_error
from popstatgensim.population.pedigree import Pedigree
from popstatgensim.simulation.designed import read_pedigree

needs_falconer = pytest.mark.skipif(
    not falconer_available(), reason="Falconer (psg-integration, with fam_impute) not installed")


def _fam_impute():
    pytest.importorskip("falconer")
    return pytest.importorskip("falconer.fam_impute")


@pytest.fixture(scope="module")
def pop():
    p = small_population(n=300, sites=240, demes=1, traits=simple_arch(n_causal=60),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=21)
    return p.run(4)


# -- a designed pedigree: grandparents, an aunt/uncle, sibs, a half-sib, a cousin ----------------

DESIGN = {
    "schema": "psgs.pedigree/1",
    "individuals": [
        {"id": "GM1", "generation": 0}, {"id": "GF1", "generation": 0},
        {"id": "GM2", "generation": 0}, {"id": "GF2", "generation": 0},
        {"id": "M", "generation": 1, "mother": "GM1", "father": "GF1"},
        {"id": "F", "generation": 1},
        {"id": "U", "generation": 1, "mother": "GM1", "father": "GF1"},
        {"id": "W", "generation": 1, "mother": "GM2", "father": "GF2"},
        {"id": "S1", "generation": 2, "mother": "M", "father": "F"},
        {"id": "S2", "generation": 2, "mother": "M", "father": "F"},
        {"id": "S3", "generation": 2, "mother": "M", "father": "F"},
        {"id": "C1", "generation": 2, "mother": "U", "father": "GF2"},
        {"id": "H1", "generation": 2, "mother": "M", "father": "GF2"},
    ],
}


@pytest.fixture(scope="module")
def designed():
    ped = read_pedigree(DESIGN)
    pop = psg.Population.from_pedigree(
        DESIGN, psg.GenomeMap.uniform(200, n_chrom=2, morgans=2.0),
        psg.founders.Independent(n=ped.n_founders), traits=simple_arch(n_causal=40), seed=3,
        keep_genotypes="all")
    ids = np.asarray(ped.role_ids)
    role = np.asarray(pop.individuals.attrs["role"])
    glob = {ids[r]: g for g, r in enumerate(role)}            # id -> global index
    return pop, ids, role, glob


# -- the family arrays (no Falconer) ------------------------------------------------------------

def test_family_arrays_follow_the_pedigree(pop):
    ind = pop.individuals
    c = pop.cohort(generations=[-2, -1])
    a = F.family_arrays(c, window=1)
    nodes = a["nodes"]
    assert np.all(np.diff(nodes) > 0) and a["n_rows"] == c.n
    gen = np.asarray(ind.generation)
    assert gen[nodes].min() == gen[c.idx].min() - 1
    # cohort members: genotype rows are cohort positions
    order = np.argsort(a["row"][a["row"] >= 0])
    np.testing.assert_array_equal(nodes[a["row"] >= 0][order], c.idx)
    assert (a["row"] < 0).sum() == nodes.size - c.n
    # a parent is a node only inside the window; otherwise unknown
    mo = np.asarray(ind.mother)[nodes]
    ok = a["mother"] >= 0
    np.testing.assert_array_equal(nodes[a["mother"][ok]], mo[ok])
    np.testing.assert_array_equal(~ok, ~np.isin(mo, nodes) | (mo < 0))
    # sex agrees with the roles
    assert np.all(a["sex"][a["mother"][ok]] == 0)
    assert np.all(a["sex"][a["father"][a["father"] >= 0]] == 1)
    # the window bounds the node set; none keeps every ancestor
    n_all = F.family_arrays(c, window=None)["nodes"].size
    n0 = F.family_arrays(c, window=0)["nodes"].size
    assert n0 <= nodes.size <= n_all and n0 < n_all
    assert n_all == np.unique(np.concatenate([c.idx, np.flatnonzero(
        np.isin(np.arange(ind.n), _ancestors(ind, c.idx)))])).size


def _ancestors(ind, idx):
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    seen = set(idx.tolist())
    stack = list(seen)
    while stack:
        x = stack.pop()
        for p in (mo[x], fa[x]):
            if p >= 0 and p not in seen:
                seen.add(int(p))
                stack.append(int(p))
    return np.array(sorted(seen))


def test_empty_cohort_is_refused(pop):
    with pytest.raises(ValueError, match="empty"):
        F.family_arrays(Cohort(pop, np.zeros(0, dtype=np.int64)))


@needs_falconer
def test_graph_kinship_equals_pedigree_kinship(pop):
    _fam_impute()
    c = pop.cohort(generations=[-2, -1])
    for window in (1, 3):
        inp = F.fam_impute_input(c, window=window)
        fam = inp.fam
        assert fam.n_rows == c.n and fam.n_nodes == inp.nodes.size
        base = int(np.asarray(pop.individuals.generation)[c.idx].min()) - window
        K = fam.kinship_matrix(inp.node_of_global(c.idx))
        phi = pop.pedigree.kinship_matrix(c.idx, base_generation=base).toarray()
        np.testing.assert_allclose(K, phi, atol=1e-12)


# -- the check: falconer:uaf_pop equals psgs "freq" ---------------------------------------------

@needs_falconer
def test_uaf_pop_equals_freq(pop):
    _fam_impute()
    c = pop.cohort()
    a = c.impute_parental("freq")
    b = c.impute_parental("falconer:uaf_pop")
    assert b.method == "falconer:uaf_pop"
    assert b.g_par.shape == a.g_par.shape and b.individuals is not None
    assert np.isfinite(b.g_par).all()
    np.testing.assert_allclose(b.g_par, a.g_par, atol=1e-5, rtol=0)     # Falconer returns float32
    assert b.n_evaluated == a.n_evaluated == c.n
    assert b.error["coverage"] == 1.0 and b.error["row_coverage"] == 1.0
    for k in ("mse", "bias", "corr", "mean_row_corr", "mean_col_corr"):
        assert b.error[k] == pytest.approx(a.error[k], rel=1e-5, abs=1e-6)
    assert b.diagnostics["n_imputed"] == c.n and b.diagnostics["falconer_key"] == "uaf_pop"
    assert b.diagnostics["sources"] == {"uaf_pop": c.n}
    assert b.diagnostics["mean_theta"] == pytest.approx(0.5, abs=0.02)
    assert b.detail.method == "uaf_pop"
    b.to_dict()                                                    # plain JSON


@needs_falconer
def test_uaf_pop_on_several_generations_and_a_site_subset(pop):
    _fam_impute()
    c = pop.cohort(generations=[0, 1, 2])
    sites = np.arange(5, 240, 3)
    a = c.impute_parental("freq", sites=sites)
    b = c.impute_parental("falconer:uaf_pop", sites=sites)
    gen = np.asarray(pop.individuals.generation)[c.idx]
    has_parent = gen > 0
    # founders have no known parent: not imputed, and not scored (the scoring set is the members
    # whose parents are known), so the coverage of the scored members is 1
    assert np.isnan(b.g_par[~has_parent]).all()
    np.testing.assert_allclose(b.g_par[has_parent], a.g_par[has_parent], atol=1e-5)
    assert b.error["coverage"] == 1.0 and b.error["row_coverage"] == 1.0
    assert b.n_evaluated == int(has_parent.sum())
    assert b.diagnostics["n_imputed"] == int(has_parent.sum())
    # asking for every row covers the founders too (uaf_pop needs no parent)
    c2 = c.impute_parental("falconer:uaf_pop", sites=sites,
                           falconer_options={"targets": np.arange(c.n)})
    np.testing.assert_allclose(c2.g_par, a.g_par, atol=1e-5)


@needs_falconer
def test_observed_recovers_parents_exactly_and_coverage_is_reported(pop):
    _fam_impute()
    c = pop.cohort(generations=[-2, -1])
    # genotype the last generation and a random half of the one before it
    rng = np.random.default_rng(0)
    g = np.asarray(pop.individuals.generation)[c.idx]
    keep = (g == g.max()) | (rng.random(c.n) < 0.5)
    sub = c.where(keep)
    r = sub.impute_parental("falconer:observed")
    # a member is covered when both parents are genotyped (members of the earlier generation
    # have parents that are not in this cohort)
    mo, fa = sub.attr("mother"), sub.attr("father")
    in_c = np.isin(mo, sub.idx) & np.isin(fa, sub.idx)
    covered = np.isfinite(r.g_par).any(axis=1)
    np.testing.assert_array_equal(covered, in_c)
    assert 0 < covered.sum() < sub.n
    assert r.error["coverage"] == pytest.approx(in_c.mean())
    assert r.error["rmse"] < 1e-6 and r.error["bias"] == pytest.approx(0, abs=1e-6)
    assert r.diagnostics["n_imputed"] == int(in_c.sum())


@needs_falconer
def test_key_keeps_case_and_options_and_errors(pop):
    _fam_impute()
    c = pop.cohort()
    with pytest.raises(ValueError, match="needs a key"):
        c.impute_parental("falconer:")
    with pytest.raises(Exception, match="no_such_method"):
        c.impute_parental("falconer:no_such_method")
    with pytest.raises(ValueError, match="falconer:<key>"):
        c.impute_parental("nope")
    # window and options are accepted and recorded
    r = c.impute_parental("Falconer:uaf_pop", window=1, falconer_options={"n_threads": 1})
    assert r.diagnostics["window"] == 1 and r.method == "falconer:uaf_pop"


# -- the default PC mean (decisions D-0111, D-0115) ---------------------------------------------

@needs_falconer
def test_which_keys_take_the_pc_mean():
    fi = _fam_impute()
    yes = ("best", "best:mean=pc", "uaf_pc", "glaive:mean=pc", "snipar_rel:mean=pc")
    no = ("best:mean=pop", "best_proband", "uaf_pop", "observed", "glaive", "snipar_rel",
          "lin_eq2")
    assert all(F._uses_pc_mean(fi.resolve(k)) for k in yes)
    assert not any(F._uses_pc_mean(fi.resolve(k)) for k in no)
    from falconer.fam_impute import _pcfreq
    assert F.PC_MEAN_MIN_FIT == _pcfreq._MIN_FIT


def _sparse(pop):
    c = pop.cohort(generations=[-2, -1])
    rng = np.random.default_rng(0)
    g = np.asarray(pop.individuals.generation)[c.idx]
    return c.where((g == g.max()) | (rng.random(c.n) < 0.5))


@needs_falconer
def test_best_is_pc_aware_by_default_and_mean_pop_opts_out(pop):
    _fam_impute()
    c = _sparse(pop)
    r = c.impute_parental("falconer:best")
    d = r.diagnostics
    assert d["mean"] == "pc" and d["cascade_mean"] == "pc"
    # nearly every member is a proband: Falconer's default unrelated set (probands in it)
    assert d["pc_mean"] == "unrelated" and d["n_pc_fit"] >= F.PC_MEAN_MIN_FIT
    assert d["n_pcs"] >= 0 and r.detail.options["cascade_mean"] == "pc"
    assert any("pc" in s for s in d["sources"])
    # the opt-outs, Falconer's: an option, or the key
    a = c.impute_parental("falconer:best", falconer_options={"mean": "pop"})
    b = c.impute_parental("falconer:best:mean=pop")
    for x in (a, b):
        assert x.diagnostics["mean"] == "pop" and x.diagnostics["cascade_mean"] == "pop"
        assert not any("pc" in s for s in x.diagnostics["sources"])
    assert a.diagnostics["pc_mean"] == "given" and b.diagnostics["pc_mean"] is None
    np.testing.assert_array_equal(a.g_par, b.g_par)
    assert not np.allclose(r.g_par, a.g_par, equal_nan=True)            # the PC form differs
    # a key without a PC form is run as before
    u = c.impute_parental("falconer:uaf_pop")
    assert u.diagnostics["mean"] == "pop" and u.diagnostics["pc_mean"] is None


@needs_falconer
def test_default_pc_mean_is_falconers_on_the_chosen_fit_set(pop):
    """The default run equals Falconer's own call with mean='pc' on the fit set chosen here."""
    _fam_impute()
    c = _sparse(pop)
    inp = F.fam_impute_input(c)
    opts, info = inp.pc_mean_options("best")
    assert opts["mean"] == "pc" and info["pc_mean"] == "unrelated"
    fit = opts["mean_options"]["unrelated"]
    assert fit.size == info["n_pc_fit"]
    ref = inp.impute("best", mean="pc", mean_options={"unrelated": fit})
    r = c.impute_parental("falconer:best")
    np.testing.assert_array_equal(np.asarray(ref.par_sum), np.asarray(r.detail.par_sum))
    # options that name the mean or its fit set are left alone
    for given in ({"mean": "pop"}, {"pcs": np.zeros((c.n, 2))},
                  {"mean_options": {"exclude": np.arange(3)}}):
        o, i = inp.pc_mean_options("best", given)
        assert i == {"pc_mean": "given"}
        assert all(o[k] is given[k] for k in given)


@needs_falconer
def test_pc_mean_fit_set_leaves_out_the_probands_when_enough_are_held_out(pop):
    """D-0105 applied to the imputation: with the founders in the cohort, the fit set is the
    unrelated members that are neither probands nor their descendants."""
    _fam_impute()
    c = pop.cohort(generations=[0, 1, 2])
    inp = F.fam_impute_input(c)
    opts, info = inp.pc_mean_options("best")
    assert info["pc_mean"] == "held_out" and info["n_pc_fit"] >= 100
    fit = opts["mean_options"]["unrelated"]
    probands = inp.probands()
    gen = np.asarray(pop.individuals.generation)[c.idx]
    np.testing.assert_array_equal(probands, np.flatnonzero(gen > 0))
    assert not np.isin(fit, probands).any()
    r = c.impute_parental("falconer:best", sites=np.arange(0, 240, 4))
    assert r.diagnostics["pc_mean"] == "held_out" and r.diagnostics["mean"] == "pc"
    assert r.diagnostics["n_pc_fit"] == info["n_pc_fit"]


@needs_falconer
def test_too_few_unrelated_members_fall_back_to_the_population_mean(designed):
    _fam_impute()
    pop, ids, role, glob = designed
    c = pop.cohort()
    with pytest.warns(UserWarning, match="too few for the PC mean"):
        r = c.impute_parental("falconer:best")
    assert r.diagnostics["pc_mean"] == "none" and r.diagnostics["mean"] == "pop"
    assert r.diagnostics["cascade_mean"] == "pop"


def test_falconer_method_without_falconer_is_an_actionable_error(pop, monkeypatch):
    from popstatgensim.core.errors import OptionalDependencyError
    import popstatgensim.estimators._falconer as ef

    def boom(module):
        raise OptionalDependencyError("this estimator needs Falconer. install it")

    monkeypatch.setattr(ef, "falconer", boom)
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        pop.cohort().impute_parental("falconer:uaf_pop")


# -- a designed pedigree round-trips ------------------------------------------------------------

@needs_falconer
def test_designed_pedigree_round_trips(designed):
    _fam_impute()
    pop, ids, role, glob = designed
    spec = {r["id"]: r for r in DESIGN["individuals"]}
    # genotype the sibs, the half-sib, the cousin and the mother M; everyone else is latent
    geno = ["S1", "S2", "S3", "H1", "C1", "M"]
    c = Cohort(pop, [glob[x] for x in geno])
    inp = F.fam_impute_input(c, window=5)
    a, fam = inp.arrays, inp.fam
    label = ids[role[a["nodes"]]]                                  # node -> design id
    # the graph reproduces the design: parents by id, sex, genotyped rows, latent nodes
    # the nodes are the genotyped and their ancestors (GM2 and W are relatives only by marriage)
    assert set(label) == set(spec) - {"GM2", "W"}
    for k, x in enumerate(label):
        for key, col in (("mother", fam.mother), ("father", fam.father)):
            want = spec[x].get(key)
            got = None if col[k] < 0 else label[col[k]]
            assert got == want, (x, key)
    assert dict(zip(label[a["row"] >= 0], a["row"][a["row"] >= 0])) == {x: i for i, x in enumerate(geno)}
    assert fam.n_nodes == len(spec) - 2 and int((fam.row >= 0).sum()) == len(geno)
    assert fam.latent.sum() == len(spec) - 2 - len(geno)
    for x in ("GM1", "M"):
        k = int(np.flatnonzero(label == x)[0])
        assert fam.sex[k] == 0
    # kinship of the graph equals the design's pedigree kinship (all individuals)
    allk = fam.kinship_matrix()
    glob_nodes = np.asarray(a["nodes"])
    phi = pop.pedigree.kinship_matrix(glob_nodes).toarray()
    np.testing.assert_allclose(allk, phi, atol=1e-12)
    # and the pedigree in the graph is the Pedigree class's own
    assert Pedigree.from_spec(DESIGN).n == len(spec)
    # the imputation behind it is right: the sibs' parents are M (genotyped) and F (latent)
    obs = inp.impute("observed")
    rows = {x: i for i, x in enumerate(geno)}
    # a proband with one genotyped parent is not an 'observed' trio
    assert np.isnan(np.asarray(obs.par_sum)).all() or obs.individuals.size == 0
    true = inp.true_parent_sum()
    st = inp.true_node_genotypes()
    k_of = {x: int(np.flatnonzero(label == x)[0]) for x in label}
    for x in geno:                                                 # truth: the design's parents
        i = rows[x]
        m, f = spec[x].get("mother"), spec[x].get("father")
        if m and f:
            np.testing.assert_array_equal(true[i], st[k_of[m]] + st[k_of[f]])
        else:
            assert np.isnan(true[i]).all()
    # the same pedigree through uaf_pop: the family does not change a lone-proband estimate
    r = inp.impute("uaf_pop")
    ok = np.isfinite(true).all(axis=1)
    np.testing.assert_allclose(np.asarray(r.par_sum)[:, :], c.view().dosages() + 2 * inp.freq, atol=1e-5)
    assert ok.all()                                            # every genotyped person has parents


@needs_falconer
def test_designed_pedigree_genotyped_trio_is_observed_exactly(designed):
    _fam_impute()
    pop, ids, role, glob = designed
    # a trio: S1 with both parents genotyped, plus the cousin C1 with latent parents
    c = Cohort(pop, [glob[x] for x in ("S1", "M", "F", "C1")])
    r = c.impute_parental("falconer:observed")
    true = F.fam_impute_input(c).true_parent_sum()
    np.testing.assert_allclose(r.g_par[0], true[0], atol=1e-6)
    assert np.isnan(r.g_par[3]).all()                              # C1's parents are latent
    assert r.error["rmse"] < 1e-6


# -- truth ----------------------------------------------------------------------------------

def test_true_parent_sum_matches_the_imputation_scoring(pop):
    c = pop.cohort(generations=[-2, -1])
    inp = F.fam_impute_input(c, sites=np.arange(0, 240, 4))
    t = inp.true_parent_sum()
    r = c.impute_parental("freq", sites=np.arange(0, 240, 4))
    assert r.error == matrix_error(t[np.isfinite(t).all(axis=1)], r.g_par[np.isfinite(t).all(axis=1)])
    store = pop.genome
    i = 7
    mo, fa = c.attr("mother")[i], c.attr("father")[i]
    np.testing.assert_array_equal(
        t[i], store.genotypes(np.array([mo]), inp.sites)[0].astype(float)
        + store.genotypes(np.array([fa]), inp.sites)[0])


def test_true_node_genotypes_and_parental_values(pop):
    c = pop.cohort(generations=[-1])
    inp = F.fam_impute_input(c, window=2, sites=np.arange(0, 240, 2))
    g = inp.true_node_genotypes()
    assert g.shape == (inp.nodes.size, 120)
    np.testing.assert_array_equal(g, pop.genome.genotypes(inp.nodes, inp.sites))
    sub = inp.true_node_genotypes(inp.node_of_global(c.idx[:3]))
    np.testing.assert_array_equal(sub, g[inp.node_of_global(c.idx[:3])])
    gv = inp.true_parental_values("y")
    mo, fa = c.attr("mother"), c.attr("father")
    v = pop.values.get("y", "additive")                          # y has one genetic component
    np.testing.assert_allclose(gv, v[mo] + v[fa])
    np.testing.assert_allclose(inp.true_parental_values("y", "additive"), gv)
    np.testing.assert_allclose(inp.true_parental_values("y", "g_add"), gv)
    y = pop.values.get("y")
    np.testing.assert_allclose(inp.true_parental_values("y", None), y[mo] + y[fa])
    # the genetic value is the effects times the centered dosages (Truth.effects_A)
    sites, b = pop.truth(c.idx, "y").effects_A["y"]
    p0 = pop.truth(c.idx, "y").p0
    x = pop.genome.genotypes(np.concatenate([mo, fa]), sites).astype(float)
    n = c.n
    np.testing.assert_allclose((x[:n] + x[n:] - 4 * p0[sites]) @ b, gv, atol=1e-8)


def test_dropped_generations_are_nan_not_an_error():
    p = small_population(n=80, sites=60, demes=1, traits=simple_arch(n_causal=10), seed=2,
                         linked=False, keep_genotypes=1)           # a dense store drops generations
    p.run(3)
    c = p.cohort()
    inp = F.fam_impute_input(c)
    assert np.isnan(inp.true_parent_sum()).all()                  # parents' genotypes dropped
    g = inp.true_node_genotypes()
    gen = np.asarray(p.individuals.generation)[inp.nodes]
    assert np.isnan(g[gen < gen.max()]).all() and np.isfinite(g[gen == gen.max()]).all()


# -- true IBD from store.origin ------------------------------------------------------------------

@pytest.fixture(scope="module")
def linked_pop():
    p = small_population(n=400, sites=300, n_chrom=3, demes=1, traits=simple_arch(n_causal=30),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=8)
    return p.run(3)


def test_true_ibd_states_of_sibs_match_the_mosaic(linked_pop):
    from popstatgensim.cohort import relatedness as R

    pop = linked_pop
    c = pop.cohort()
    inp = F.fam_impute_input(c)
    ibd = inp.true_ibd()
    pairs = c.pairs("full_siblings")
    assert pairs.shape[0] > 50 and ibd.n > 0
    assert set(np.unique(ibd.state)) == {0, 1, 2}
    # segments partition each pair's sites; boundaries are sites; never cross a chromosome
    chrom, pos = inp.chrom, inp.pos
    key = ibd.row1 * c.n + ibd.row2
    for k in np.unique(key)[:20]:
        sel = key == k
        s, e, ch = ibd.start_bp[sel], ibd.end_bp[sel], ibd.chrom[sel]
        for cc in np.unique(ch):
            m = ch == cc
            sites = pos[chrom == cc]
            ss, ee = s[m], e[m]
            assert ss[0] == sites[0] and ee[-1] == sites[-1]
            idx_s = np.searchsorted(sites, ss)
            idx_e = np.searchsorted(sites, ee)
            np.testing.assert_array_equal(sites[idx_s], ss)
            np.testing.assert_array_equal(idx_s[1:], idx_e[:-1] + 1)
    # state at every site equals the mosaic's exact IBD1/IBD2 runs (ticks of the sites)
    segs = R.ibd_segments_among(pop, c.idx)
    st = R.ibd_states(pop, segs)
    ticks = np.asarray(pop.genome.map.ticks)
    sch = np.asarray(pop.genome.map.chrom)
    for (i, j) in pairs[:25]:
        want = np.zeros(inp.view.m, dtype=np.int8)
        sel = (st.i == c.idx[i]) & (st.j == c.idx[j])
        for ci, a, b, s in zip(st.chrom[sel], st.start_tick[sel], st.end_tick[sel], st.state[sel]):
            want[(sch == ci) & (ticks >= a) & (ticks < b)] = s
        got = np.zeros(inp.view.m, dtype=np.int8)
        k = (ibd.row1 == i) & (ibd.row2 == j)
        for ch, a, b, s in zip(ibd.chrom[k], ibd.start_bp[k], ibd.end_bp[k], ibd.state[k]):
            got[(chrom == ch) & (pos >= a) & (pos <= b)] = s
        np.testing.assert_array_equal(got, want)
    # genome-wide proportions of full sibs: IBD0 1/4, IBD1 1/2, IBD2 1/4 on average
    length = (ibd.end_bp - ibd.start_bp + 1).astype(float)
    tot = length.sum()
    share = [length[ibd.state == s].sum() / tot for s in (0, 1, 2)]
    np.testing.assert_allclose(share, [0.25, 0.5, 0.25], atol=0.04)


def test_true_ibd_options_and_snipar_layout(linked_pop):
    c = linked_pop.cohort()
    inp = F.fam_impute_input(c)
    pairs = c.pairs("full_siblings")[:6]
    a = inp.true_ibd(pairs, max_pairs_per_chunk=2)                # chunking does not matter
    b = inp.true_ibd(pairs)
    for x, y in zip(a.arrays(), b.arrays()):
        np.testing.assert_array_equal(x, y)
    nz = inp.true_ibd(pairs, include_ibd0=False)
    assert nz.n < b.n and (nz.state > 0).all()
    row1, row2, chrom, s, e, st = b.arrays()
    id1, id2, s1, e1, st1 = b.for_chrom(int(chrom[0]))
    assert id1.size == int((chrom == chrom[0]).sum()) and (s1 <= e1).all()
    assert inp.true_ibd(np.zeros((0, 2), dtype=np.int64)).n == 0
    with pytest.raises(IndexError):
        inp.true_ibd(np.array([[0, c.n]]))
    # the segments feed the snipar array API unchanged when snipar is installed
    arrays = pytest.importorskip("snipar.imputation.arrays", reason="snipar fork not installed")
    d = arrays.ibd_dict_from_segments(*b.for_chrom(int(chrom[0])))
    assert len(d) == len(np.unique(row1[chrom == chrom[0]] * c.n + row2[chrom == chrom[0]]))


def test_true_ibd_on_an_unlinked_store_needs_origin_tracking():
    p = small_population(n=60, sites=50, demes=1, traits=simple_arch(n_causal=10), linked=False,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=4,
                         storage_options={"track_origin": True})
    p.run(2)
    c = p.cohort()
    ibd = F.fam_impute_input(c).true_ibd()
    assert ibd.n > 0 and set(np.unique(ibd.state)) <= {0, 1, 2}
    q = small_population(n=60, sites=50, demes=1, traits=simple_arch(n_causal=10), linked=False,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=4)
    q.run(2)
    with pytest.raises(ValueError, match="track_origin"):
        F.fam_impute_input(q.cohort()).true_ibd()


# -- admixed scenario: what psgs supports --------------------------------------------------------

def test_admixture_and_between_deme_mating_are_supported():
    fo = psg.founders.Structured.islands(2, n=80, fst=0.05, admixture=("dirichlet", 1.0),
                                         n_admixed=80)
    p = psg.Population(genome=psg.GenomeMap.uniform(120, n_chrom=2, morgans=2.0), founders=fo,
                       structure=psg.Structure.islands(3, n=80, m=0.15), deme_map=[0, 1, 2],
                       traits=simple_arch(n_causal=20), seed=6)
    p.run(3)
    ind = p.individuals
    mo, fa, deme = np.asarray(ind.mother), np.asarray(ind.father), np.asarray(ind.deme)
    has = (mo >= 0) & (fa >= 0)
    # parents born in different demes mate (migration into a common mating deme)
    assert (deme[mo[has]] != deme[fa[has]]).mean() > 0.05
    # ancestry proportions are carried to descendants (as the mean of the parents')
    anc = [np.asarray(ind.attrs[f"ancestry_deme{k}"]) for k in (0, 1)]
    child = np.flatnonzero(has)
    for a in anc:
        np.testing.assert_allclose(a[child], (a[mo[child]] + a[fa[child]]) / 2, atol=1e-6)
    assert np.var(anc[0][np.asarray(ind.generation) == 3]) > 0.01   # a genuine mixture
    # the adapter takes such a cohort unchanged
    c = p.cohort()
    a = F.family_arrays(c)
    assert a["nodes"].size > c.n


@needs_falconer
def test_adapter_on_structured_population_uaf_pop_equals_freq():
    _fam_impute()
    p = small_population(n=120, sites=100, demes=2, traits=simple_arch(n_causal=20), seed=9,
                         structure=psg.Structure.islands(2, n=120, m=0.1),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()))
    p.run(2)
    c = p.cohort()
    a, b = c.impute_parental("freq"), c.impute_parental("falconer:uaf_pop")
    np.testing.assert_allclose(b.g_par, a.g_par, atol=1e-5)


def test_true_ibd_mosaic_sweep_matches_origin_decode_exactly():
    """PSGS-E7: `FamImputeInput.true_ibd` mosaic sweep matches site-level `store.origin`
    run-length encoding identically across full/subset sites, skipped chromosomes, inbred/sib/
    unrelated/self pairs, and include_ibd0 True/False."""
    mp = psg.GenomeMap.uniform(300, n_chrom=4, morgans=4.0)
    p = psg.Population(
        genome=mp,
        founders=psg.founders.Independent(n=40),
        mating=psg.Mating(offspring=psg.Offspring.poisson()),
        seed=17,
    )
    p.run(5)                                  # several generations so inbreeding & crossovers occur
    c = p.cohort()
    store = p.genome
    # Mix of full sibs, self pairs, and arbitrary pairs
    sibs = c.pairs("full_siblings")[:15]
    extra = np.array([[0, 0], [0, 1], [1, 2], [2, 3], [0, c.n - 1]], dtype=np.int64)
    pairs = np.vstack([sibs, extra]) if sibs.size else extra
    # Test both all sites and a sparse subset skipping chromosome 1 entirely
    subset = np.sort(np.concatenate([
        np.arange(0, 75, 7),                  # chrom 0
        np.arange(150, 225, 11),              # chrom 2 (chrom 1 skipped!)
        np.arange(225, 300, 9),               # chrom 3
    ]))
    for sites in (None, subset):
        fi = F.fam_impute_input(c, sites=sites)
        oi = store.origin(c.idx[pairs[:, 0]], fi.sites)
        oj = store.origin(c.idx[pairs[:, 1]], fi.sites)
        ref_p, ref_ch, ref_s, ref_e, ref_st = F._runs(F._pair_states(oi, oj), fi.chrom, fi.pos)
        for include_ibd0 in (True, False):
            got = fi.true_ibd(pairs, include_ibd0=include_ibd0)
            if include_ibd0:
                rp, rch, rs, re_, rst = ref_p, ref_ch, ref_s, ref_e, ref_st
            else:
                k = ref_st > 0
                rp, rch, rs, re_, rst = ref_p[k], ref_ch[k], ref_s[k], ref_e[k], ref_st[k]
            assert np.array_equal(got.row1, pairs[rp, 0])
            assert np.array_equal(got.row2, pairs[rp, 1])
            assert np.array_equal(got.chrom, rch)
            assert np.array_equal(got.start_bp, rs)
            assert np.array_equal(got.end_bp, re_)
            assert np.array_equal(got.state, rst.astype(np.int8))
