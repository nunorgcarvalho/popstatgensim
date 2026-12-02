"""Adapter from a simulated cohort to Falconer's ``fam_impute``, with the simulator's truth.

Falconer's ``fam_impute`` imputes the parents of genotyped people from their family. It never
imports popstatgensim; this module is the popstatgensim side of the hand-over. For a `Cohort` it
builds what ``falconer.fam_impute.impute`` takes, and it exposes what the simulator knows, so that
an imputation can be scored:

- ``fam``: a ``falconer.fam_impute.FamilyGraph`` over the cohort and its ancestors. Cohort members
  are the genotyped nodes (genotype row = position in the cohort); an ancestor that is not in the
  cohort is a latent node. Ancestors are kept up to ``window`` generations above the cohort's
  earliest generation (default 3; ``None`` keeps every ancestor). A parent outside the window is
  unknown in the graph, so the graph's founders are the individuals of the window's first
  generation and its kinship is relative to them, like `Cohort.pedigree_kinship` with that
  ``base_generation``.
- ``geno``: ``(view.packed_bed(), view.n)``, the PLINK-packed genotypes of the cohort at the sites,
  counting allele ``"A"`` (A1), as Falconer reads them.
- `FamImputeInput.true_ibd`: the true IBD states of full-sibling pairs as segments
  ``(row1, row2, chrom, start_bp, end_bp, state)``, read from ``store.origin`` (the founder
  haplotype each haplotype copies), for snipar.
- the truth: `true_parent_sum` (the realized ``x_mother + x_father`` of each member),
  `true_node_genotypes` (the genotypes of any node, latent ones included) and
  `true_parental_values` (the sum of the parents' values of a trait component).

`Cohort.impute_parental` accepts ``"falconer:<key>"`` methods through this module
(`FamImputeInput.impute_parental`), so the result is scored by the same NaN-safe
`cohort.impute.matrix_error` as the built-in methods, and ``error["coverage"]`` says how much of
the matrix the method imputed.

Falconer is an optional dependency, imported when it is first needed (`estimators._falconer`).
Everything that does not call Falconer (`family_arrays`, the truth, the IBD) works without it.

Notes
-----
**IBD is IBD since the founders**, as everywhere in popstatgensim (see `genome.ibd`): two
haplotypes are IBD where they copy the same founder haplotype. For an outbred parent this is the
sibling's IBD state exactly. For an inbred parent whose two haplotypes both copy one founder
haplotype, a sibling pair can be called IBD at a site where the transmitted parental haplotypes
differ; that is a property of the founder-based definition and is rare in a window of a few
generations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

__all__ = ["FamImputeInput", "TrueIBD", "family_arrays", "fam_impute_input", "family_graph"]

#: Prefix of the methods of `Cohort.impute_parental` that run Falconer's ``fam_impute``.
PREFIX = "falconer:"


# -- the family -------------------------------------------------------------------------------

def _window_nodes(ind, idx: np.ndarray, window: int | None) -> np.ndarray:
    """Global indices of ``idx`` and of their ancestors in generations >= first - ``window``."""
    gen = np.asarray(ind.generation)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    lo = None if window is None else int(gen[idx].min()) - int(window)
    keep = np.zeros(ind.n, dtype=bool)
    keep[idx] = True
    front = np.unique(idx)
    while front.size:
        par = np.concatenate([mo[front], fa[front]])
        par = par[par >= 0]
        if lo is not None:
            par = par[gen[par] >= lo]
        par = np.unique(par)
        par = par[~keep[par]]
        keep[par] = True
        front = par
    return np.flatnonzero(keep)


def family_arrays(cohort, window: int | None = 3) -> dict[str, np.ndarray]:
    """The arrays of ``FamilyGraph.from_pedigree`` for a cohort and its ancestors (no Falconer).

    Parameters
    ----------
    cohort : Cohort
    window : int or None
        Ancestors are kept down to ``window`` generations above the cohort's earliest
        generation; None keeps all of them.

    Returns
    -------
    dict
        ``nodes`` (N,) global indices (ascending, so every parent precedes its children),
        ``mother``, ``father`` (N,) node indices or -1 (an unknown parent, or one outside the
        window), ``row`` (N,) cohort position or -1 for a latent node, ``sex`` (N,) int8
        (0 female, 1 male), ``generation`` (N,), and ``n_rows`` (the cohort size).
    """
    pop = cohort.pop
    ind = pop.individuals
    if cohort.n == 0:
        raise ValueError("the cohort is empty")
    nodes = _window_nodes(ind, cohort.idx, window)
    node_of = np.full(ind.n, -1, dtype=np.int64)
    node_of[nodes] = np.arange(nodes.size, dtype=np.int64)
    mo, fa = np.asarray(ind.mother)[nodes], np.asarray(ind.father)[nodes]
    mother = np.where(mo >= 0, node_of[np.maximum(mo, 0)], -1)
    father = np.where(fa >= 0, node_of[np.maximum(fa, 0)], -1)
    row = np.full(nodes.size, -1, dtype=np.int64)
    row[node_of[cohort.idx]] = np.arange(cohort.n, dtype=np.int64)
    return {"nodes": nodes, "mother": mother.astype(np.int64), "father": father.astype(np.int64),
            "row": row, "sex": np.asarray(ind.sex)[nodes].astype(np.int8),
            "generation": np.asarray(ind.generation)[nodes], "n_rows": cohort.n}


def _graph(arrays: dict):
    from ..estimators._falconer import falconer

    return falconer("fam_impute").FamilyGraph.from_pedigree(
        arrays["mother"], arrays["father"], arrays["row"], arrays["sex"],
        n_rows=arrays["n_rows"])


def family_graph(cohort, window: int | None = 3):
    """``falconer.fam_impute.FamilyGraph`` of a cohort and its ancestors (see `family_arrays`)."""
    return _graph(family_arrays(cohort, window))


# -- truth: IBD --------------------------------------------------------------------------------

@dataclass(frozen=True)
class TrueIBD:
    """True IBD state segments of pairs of cohort members, over the sites of the view.

    Attributes
    ----------
    row1, row2 : (s,) int64
        Cohort positions (genotype rows) of the pair, in the order the pair was given.
    chrom : (s,) int64
        The map's chromosome value of the segment (segments never cross chromosomes).
    start_bp, end_bp : (s,) int64
        First and last site of the segment, in base pairs, **both inclusive** (what
        ``snipar.imputation.arrays.ibd_dict_from_segments`` reads).
    state : (s,) int8
        0, 1 or 2: the number of parental haplotypes the pair shares there.

    The segments of a pair partition the view's sites: a run ends where the state, or the
    chromosome, changes.
    """

    row1: np.ndarray
    row2: np.ndarray
    chrom: np.ndarray
    start_bp: np.ndarray
    end_bp: np.ndarray
    state: np.ndarray

    @property
    def n(self) -> int:
        return int(self.row1.size)

    def arrays(self) -> tuple[np.ndarray, ...]:
        """``(row1, row2, chrom, start_bp, end_bp, state)``."""
        return self.row1, self.row2, self.chrom, self.start_bp, self.end_bp, self.state

    def for_chrom(self, chrom: int) -> tuple[np.ndarray, ...]:
        """``(id1, id2, start_bp, end_bp, state)`` of one chromosome (snipar's per-chromosome
        input; ``id`` are the rows)."""
        k = self.chrom == chrom
        return self.row1[k], self.row2[k], self.start_bp[k], self.end_bp[k], self.state[k]


def _pair_states(oi: np.ndarray, oj: np.ndarray) -> np.ndarray:
    """(P, m) int8 IBD state of pairs from the founder haplotypes they copy, ``(P, 2, m)`` each."""
    m00 = oi[:, 0] == oj[:, 0]
    m11 = oi[:, 1] == oj[:, 1]
    m01 = oi[:, 0] == oj[:, 1]
    m10 = oi[:, 1] == oj[:, 0]
    two = (m00 & m11) | (m01 & m10)
    any_ = m00 | m11 | m01 | m10
    return (any_.astype(np.int8) + two.astype(np.int8))


def _runs(state: np.ndarray, chrom: np.ndarray, pos: np.ndarray):
    """Run-length encode (P, m) states along the sites, cut at chromosome changes.

    Returns ``(pair, chrom, start_bp, end_bp, state)`` per run, ordered by pair then site.
    """
    P, m = state.shape
    flat = state.reshape(-1)
    cut = np.zeros(m, dtype=bool)
    cut[0] = True
    cut[1:] = chrom[1:] != chrom[:-1]
    new = np.empty(P * m, dtype=bool)
    new[0] = True
    new[1:] = flat[1:] != flat[:-1]
    new |= np.tile(cut, P)
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], P * m) - 1
    site_s, site_e = starts % m, ends % m
    return (starts // m, chrom[site_s].astype(np.int64), pos[site_s].astype(np.int64),
            pos[site_e].astype(np.int64), flat[starts])


# -- the adapter -------------------------------------------------------------------------------

@dataclass(eq=False)
class FamImputeInput:
    """What ``falconer.fam_impute.impute`` takes for a cohort, plus the simulator's truth.

    Build it with `fam_impute_input`. Attributes: ``cohort``; ``view`` (the genotype view at the
    sites); ``sites`` (m,) global site indices; ``geno`` = ``(view.packed_bed(), view.n)``, whose
    columns are the sites and whose rows are the cohort members; ``nodes`` (N,) global indices of
    the graph's nodes; ``fam`` (the FamilyGraph, built on first use because it needs Falconer);
    ``window``; ``chrom``, ``pos`` (bp), ``cm`` (m,) per-site map arrays; ``freq`` (m,) the
    cohort's in-sample frequency of allele ``"A"``.

    A cohort row is a genotype row of ``geno``, so ``result.individuals`` of a Falconer result
    are cohort positions and ``cohort.idx[result.individuals]`` the global indices.
    """

    cohort: Any
    view: Any
    sites: np.ndarray = field(repr=False)
    window: int | None
    arrays: dict = field(repr=False)
    _geno: Any = field(default=None, repr=False)
    _fam: Any = field(default=None, repr=False)

    # -- inputs ---------------------------------------------------------------------------------

    @property
    def nodes(self) -> np.ndarray:
        return self.arrays["nodes"]

    @property
    def geno(self) -> tuple[np.ndarray, int]:
        """``(packed, n)`` as Falconer's ``geno.Bed``-free input (made once)."""
        if self._geno is None:
            self._geno = (self.view.packed_bed(), self.view.n)
        return self._geno

    @property
    def fam(self):
        """The ``FamilyGraph`` (made once)."""
        if self._fam is None:
            self._fam = _graph(self.arrays)
        return self._fam

    @property
    def freq(self) -> np.ndarray:
        return np.asarray(self.view.freq)

    @property
    def chrom(self) -> np.ndarray:
        return np.asarray(self.view.map.chrom)

    @property
    def pos(self) -> np.ndarray:
        return np.asarray(self.view.map.pos_bp)

    @property
    def cm(self) -> np.ndarray:
        return np.asarray(self.view.map.pos_cm)

    def node_of_global(self, individuals) -> np.ndarray:
        """Graph node of global individual indices (-1 when not a node)."""
        out = np.full(self.cohort.pop.individuals.n, -1, dtype=np.int64)
        out[self.nodes] = np.arange(self.nodes.size, dtype=np.int64)
        return out[np.asarray(individuals, dtype=np.int64)]

    # -- running Falconer ---------------------------------------------------------------------------

    def impute(self, method="uaf_pop", **options):
        """``falconer.fam_impute.impute`` on this cohort; returns its ``FamImputeResult``.

        ``options`` go to ``impute`` (``targets``, ``mean``, ``freq``, ``ibd``, ``kinship``,
        ``n_threads``, ...). ``chrom``, ``pos`` and ``cm`` are filled from the map unless given.
        ``ibd="true"`` is replaced by `true_ibd` of the cohort's full-sibling pairs.
        """
        from ..estimators._falconer import falconer

        fi = falconer("fam_impute")
        kw = {"chrom": self.chrom, "pos": self.pos, "cm": self.cm}
        kw.update(options)
        if isinstance(kw.get("ibd"), str) and kw["ibd"] == "true":
            kw["ibd"] = self.true_ibd().arrays()
        return fi.impute(self.geno, self.fam, method, **kw)

    def impute_parental(self, key: str, *, options: Mapping | None = None):
        """The ``ParentalImputation`` of `Cohort.impute_parental` for the key after ``falconer:``.

        ``g_par`` is the result's parental sum as float64 on the 0..4 scale of allele ``"A"``;
        probands the method did not cover (and cohort members that are not probands, such as
        those with no known parent) are NaN. ``diagnostics`` summarize the coverage;
        ``detail`` is the ``FamImputeResult``. The scoring is the caller's.
        """
        res = self.impute(key, **dict(options or {}))
        n, m = self.view.n, self.view.m
        g_par = np.full((n, m), np.nan)
        if len(res.individuals):
            g_par[np.asarray(res.individuals, dtype=np.int64)] = np.asarray(
                res.par_sum, dtype=np.float64)
        covered = np.isfinite(g_par).any(axis=1) if m else np.zeros(n, dtype=bool)
        theta = np.asarray(res.theta, dtype=np.float64)
        src, cnt = np.unique(np.asarray(res.source).astype(str), return_counts=True)
        diag = {"falconer_key": str(key), "method": str(res.method),
                "n_probands": int(len(res.individuals)), "n_imputed": int(covered.sum()),
                "n_members": int(n), "window": self.window,
                "n_nodes": int(self.nodes.size),
                "n_latent": int((self.arrays["row"] < 0).sum()),
                "sources": {str(s) if s else "none": int(c) for s, c in zip(src, cnt)},
                "mean_theta": (float(np.nanmean(theta)) if np.isfinite(theta).any()
                               else math.nan)}
        return g_par, diag, res

    # -- truth ----------------------------------------------------------------------------------

    def _have(self, glob: np.ndarray) -> np.ndarray:
        """True where the individuals' genotypes are still kept by the store."""
        ind = self.cohort.pop.individuals
        store = self.cohort.pop.genome
        avail = np.array([store.has_genotypes(ind.generation_slice(g))
                          for g in range(ind.n_generations)], dtype=bool)
        return avail[np.asarray(ind.generation)[np.asarray(glob, dtype=np.int64)]]

    def true_node_genotypes(self, nodes=None) -> np.ndarray:
        """(len(nodes), m) float32 true dosages of allele ``"A"`` of graph nodes at the sites
        (default every node, latent ones included); NaN rows where the store no longer keeps the
        node's generation (``keep_genotypes``)."""
        nodes = (np.arange(self.nodes.size) if nodes is None
                 else np.asarray(nodes, dtype=np.int64))
        glob = self.nodes[nodes]
        out = np.full((glob.size, self.view.m), np.nan, dtype=np.float32)
        ok = self._have(glob)
        if ok.any():
            out[ok] = self.cohort.pop.genome.genotypes(glob[ok], self.sites)
        return out

    def true_parent_sum(self) -> np.ndarray:
        """(n, m) float64 true ``x_mother + x_father`` of each member (allele ``"A"`` dosages,
        0..4); NaN rows where a parent is unknown or its genotypes are no longer kept."""
        c = self.cohort
        out = np.full((c.n, self.view.m), np.nan)
        kept, mo, fa = c.with_parents()
        if kept.n:
            store = c.pop.genome
            pos = c._lookup()[kept.idx]
            out[pos] = (store.genotypes(mo, self.sites).astype(np.float64)
                        + store.genotypes(fa, self.sites))
        return out

    def true_parental_values(self, trait: str, component: str | None = "g") -> np.ndarray:
        """(n,) float64 sum of the two parents' values of a trait, NaN where a parent is unknown
        or its value is undefined.

        ``component`` is ``"g"`` (default: the trait's genetic value, as `Cohort.truth` defines
        it), ``"g_add"`` (its additive part), the name of a stored component (``"additive"``,
        ...), or None for the observed value ``y``.
        """
        pop, idx = self.cohort.pop, self.cohort.idx
        if component in ("g", "g_add"):
            from ..traits.components.base import parse_ref
            from ..traits.truth import additive_parts, g_parts

            arch = pop.architecture.spec
            parts = (g_parts if component == "g" else additive_parts)(arch, trait)
            out = np.zeros(idx.size)
            for ref, w in parts.items():
                t, c = parse_ref(ref)
                out += w * np.asarray(pop.values.get(t, c, individuals=idx,
                                                     relation="parents_mean"), dtype=np.float64)
            return 2.0 * out
        mean = pop.values.get(trait, component, individuals=idx, relation="parents_mean")
        return 2.0 * np.asarray(mean, dtype=np.float64)

    def true_ibd(self, pairs=None, *, include_ibd0: bool = True,
                 max_pairs_per_chunk: int | None = None) -> TrueIBD:
        """True IBD state segments of pairs of members, from ``store.origin``.

        Parameters
        ----------
        pairs : (k, 2) int array, optional
            Cohort positions. Default: every full-sibling pair of the cohort
            (``cohort.pairs("full_siblings")``), the pairs snipar uses.
        include_ibd0 : bool
            Also report state-0 segments (default; snipar's IBD input has them).
        max_pairs_per_chunk : int, optional
            Pairs decoded at once (default sized to about 64 MB of founder labels).

        Needs a store that tracks origin (a mosaic store, or ``DenseStore(track_origin=True)``).
        """
        c = self.cohort
        pr = c.pairs("full_siblings") if pairs is None else np.asarray(pairs, dtype=np.int64)
        pr = pr.reshape(-1, 2)
        empty = np.zeros(0, dtype=np.int64)
        if pr.shape[0] == 0:
            return TrueIBD(empty, empty, empty, empty, empty, np.zeros(0, dtype=np.int8))
        if pr.min() < 0 or pr.max() >= c.n:
            raise IndexError(f"pairs must hold cohort positions in [0, {c.n})")
        store = c.pop.genome
        chrom, bp = self.chrom, self.pos
        m = self.view.m
        step = (max(1, int(8e6 // max(m, 1))) if max_pairs_per_chunk is None
                else int(max_pairs_per_chunk))
        parts = []
        for a in range(0, pr.shape[0], step):
            sub = pr[a:a + step]
            oi = store.origin(c.idx[sub[:, 0]], self.sites)
            oj = store.origin(c.idx[sub[:, 1]], self.sites)
            p, ch, s, e, st = _runs(_pair_states(oi, oj), chrom, bp)
            parts.append((p + a, ch, s, e, st))
        p, ch, s, e, st = (np.concatenate(x) for x in zip(*parts))
        if not include_ibd0:
            k = st > 0
            p, ch, s, e, st = p[k], ch[k], s[k], e[k], st[k]
        return TrueIBD(row1=pr[p, 0], row2=pr[p, 1], chrom=ch, start_bp=s, end_bp=e,
                       state=st.astype(np.int8))


def fam_impute_input(cohort, sites=None, *, window: int | None = 3) -> FamImputeInput:
    """The inputs of Falconer's ``fam_impute`` for a cohort, and the truth to score them with.

    Parameters
    ----------
    cohort : Cohort
        The genotyped people (a sampling design's cohort, or any cohort). Its position order is
        the genotype row order.
    sites : global site indices, optional
        Default all sites (the cohort's view; strictly increasing).
    window : int or None
        Generations of ancestors above the cohort's earliest generation kept as latent nodes
        (default 3; None keeps all). Parents outside the window are unknown in the graph.

    Falconer is needed only when ``fam`` or `FamImputeInput.impute` is used.
    """
    view = cohort.view(sites)
    return FamImputeInput(cohort=cohort, view=view, sites=np.asarray(view.sites), window=window,
                          arrays=family_arrays(cohort, window))
