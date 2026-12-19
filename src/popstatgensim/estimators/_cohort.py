"""Estimators on a cohort: relationship matrices from the cohort, truth from the simulator.

`greml(cohort, trait, components=...)` (and `he` the same way) builds the relationship
matrices named by ``components`` from a `Cohort`, reads the phenotype, and attaches the
simulator's true values of the parameters whose true value is unambiguous.

Components
----------
``"snp"``       genomic GRM of the cohort's genotypes (`Cohort.grm`), label ``snp``
``"ibd"``       twice the exact realized kinship since the founders (`Cohort.ibd_kinship`),
                label ``ibd`` (needs a mosaic store)
``"pedigree"``  twice the expected pedigree kinship (`Cohort.pedigree_kinship`), label
                ``pedigree``, tracing ``depth`` generations of ancestry above the cohort's
                earliest generation (default 3, enough for every relationship of kinship
                >= 1/64: second cousins share great-grandparents). Ancestors further up are
                treated as unrelated founders, so relatedness through them counts as zero and
                the matrix stays sparse in deep pedigrees.
``"snp_partition"``  one genomic GRM per class of a partition of the SNPs
                (`cohort.grm_partition`; needs ``partition=``, options in ``partition_options``),
                labeled by class; alone, never with another component. `greml` passes them to
                Falconer with their polymorphic SNP counts, so ``enrichment[<class>]`` is
                reported
``"rdr"``       the three relatedness-disequilibrium matrices (`Cohort.rdr_grms`), labels
                ``o`` (offspring), ``p`` (parental) and ``op`` (cross). From the true parental
                genotypes (the members whose parents have genotypes), or, with ``imputed=`` (a
                `ParentalImputation` of the cohort), from imputed parental sums, exactly as a
                real-data analysis would run it; see "RDR from imputed parents". Fitted
                alone, through ``falconer.rdr.fit`` (see "The RDR fit"). Every other
                matrix is built on the members used too

RDR from imputed parents
------------------------
``greml(cohort, "y", components="rdr", imputed=r)`` (and ``he``) fits RDR on the members of the
imputation ``r = cohort.impute_parental(method)`` that carry information about their parents:
`Cohort.rdr_grms` leaves out those with ``theta_perp < min_theta_perp`` (default 0.01, ``None``
keeps everyone; Falconer's information rule, decisions D-0065 and D-0068). The matrices are
Falconer's (`falconer.grm.rdr` on the imputed sums), the fit is Falconer's (``falconer.rdr.fit``), the
rule is Falconer's (`rdr_information`): this module only chooses the members and passes the
pieces. PCs (``pcs=``) are the scores of the members used. The result says what was left out:
``messages[0]`` (one line) and ``diagnostics["rdr"]`` (``parents``: ``"true"`` or the imputation
method; with an imputation also ``min_theta_perp``, ``n_imputed``, ``n_kept``, ``n_excluded``,
``excluded_by_source`` and ``n_unknown``). The truth below is the same estimand either way, taken
over the members used. The fit also reports the N_eff of each component (``diagnostics["neff"]``
and a line in ``messages``; `estimators.rdr`) from the ``theta_perp`` of the members used: 1 each
with true parents (the truth plug-in), the imputation's own with ``imputed=``.

The RDR fit. With ``components="rdr"`` alone, `greml` and `he` fit through `estimators.rdr`,
which calls ``falconer.rdr.fit`` (``method="reml"`` for `greml`, ``"he"`` for `he`): the fit a
real-data analysis runs, and the one code path of the RDR fit in this package (the
``estimator.greml`` / ``estimator.he`` quantities on an ``rdr`` record take it too). The PCs
(``pcs=k``) go to it apart from the other covariates, so the variance along them is returned to
the totals. The estimates are those of the plain fit (``var[o]``, ``var[p]``, ``var[op]``,
``var_e``, ``h2[...]``, ``beta[...]``; the PC columns are named ``pc1``, ..., the probands' own
next to parental PCs ``dpc1``, ...) plus ``v_direct``, ``v_nondirect``, ``h2_direct``,
``h2_nondirect`` and, with PCs, the PC parts of ``falconer.rdr.fit`` (`estimators.rdr`);
``diagnostics["rdr_fit"]`` describes the fit. The RDR matrices next to other components
(``components=("rdr", "snp")``) are a plain multi-component fit, without the totals.

Which PCs (``pc_set``, decision D-0083; ``pc_fit``, decision D-0105). One Falconer PCA over the
sites of the RDR matrices (all sites with true parents, the imputation's sites with
``imputed=``) gives the probands' own scores ``C``; the parental PCs ``P`` are the parental sums
/ 2 projected onto the same components by ``falconer.rdr.parental_pcs`` (the true parents'
genotypes, or the imputation's ``g_par`` with ``imputed=``). The PCA is fitted without the
probands (``pc_fit``):

- ``"held_out"`` (the default): on members of the cohort that are neither used by the fit, nor
  descendants of a member used, nor an identical twin of one, and the probands are projected
  (``falconer.rdr.proband_pcs``), so ``C`` and ``P`` are scored alike and ``C - P`` is the
  segregation term. The fit set is the unrelated ones among them (``falconer.rdr.pc_fit_rows``:
  unrelated beyond degree 3; parents and siblings of probands may be in it). When those number
  fewer than ``RDR_PC_FIT_MIN`` (100) and all held-out members are more, all of them are used,
  relatives included (also free of the artifact in falconer's bench). When even those are fewer
  than ``RDR_PC_FIT_MIN`` (nearly every member is a proband, as with imputed parents in a dense
  cohort), the PCA falls back to the members used, as ``"used"``, with a warning and a line in
  ``messages``; pass a reference cohort to avoid that (falconer's F-2 bench found the fit without
  a parental-PC correction little affected by in-sample scores; what uses the segregation
  variance ``Var(C - P)`` is). A related fit set is said in ``messages`` too.
- ``"used"``: on the members used, as before D-0105. Every proband then has an in-sample score,
  inflated along the weak PCs against its projected parents, so ``C - P`` is too large and
  correlated with ``P`` there (``falconer.rdr``, "Fit the PCA without the probands").
- a `Cohort` of the same population (a reference panel, say): fitted on it and the probands
  projected; refused if it holds a member used, a descendant or an identical twin of one.

``diagnostics["rdr"]`` records ``pc_fit`` (``"held_out"``, ``"held_out_related"``, ``"used"``,
``"used_fallback"`` or ``"reference"``) and ``n_pc_fit``, the size of the fit set. The PC sets:

- ``"both"`` (the default): ``P`` as ``pcs`` and ``C`` as ``direct_pcs``. Given the parents'
  PCs, the probands' PC effects are identified within families and are direct, so the variance
  along them (``pc_direct``) goes to the direct total and the rest (``pc_parental``,
  ``pc_cross``) to the non-direct total; ``pc_seg_*`` are reported too (the two sets are on the
  same axes). With imputed parents, use a PC-aware imputation: it keeps the imputation error
  along ancestry, which the probands' PCs would otherwise pick up, small (see ``falconer.rdr``
  and ``falconer/fam_impute/methods/rdr.md``). ``impute_parental("falconer:best")`` is
  PC-aware by default (decisions D-0111, D-0115; `cohort.impute`); ``"falconer:best:mean=pop"``
  is the pooled opt-out.
- ``"parental"``: ``P`` as ``pcs``, its variance (``pc_var``) to the non-direct total.
- ``"proband"``: ``C`` as ``pcs``, its variance (``pc_var``) to the non-direct total, which also
  moves any direct effect along ancestry there.

``diagnostics["rdr"]["pc_set"]`` records the set (with PCs).

``ldsc_h2``, ``ldsc_rg`` and ``prscs`` take a cohort the same way (``ldsc_h2(cohort, trait,
reference=...)``, see `records_on_cohort`): the cohort is the GWAS sample, and the LD Scores or LD
blocks come from ``reference`` (a cohort, default the GWAS cohort itself; a separate panel is the
usual choice), the records being built internally.

Truth
-----
Filled from the cohort's `Truth` (variances with ``ddof=0`` over the individuals used), only for
a trait without a link (on a liability scale the observed-scale target is ambiguous):

- one of ``snp`` / ``ibd`` / ``pedigree`` alone: ``var[<label>] = Var(g)`` and
  ``h2[<label>] = h2 = Var(g) / Var(y)``, the additive variance of the individuals' own
  genotypes, whatever else the trait has (indirect effects, structure-linked environment): the
  gap between estimate and truth is then the bias being studied;
- several of them: only ``h2``, the total genetic share;
- ``rdr`` alone: ``var[o] = v_direct = Var(g)``, and, when every parental effect of the trait is
  a ``ParentalGenetic`` on both parents (no ``Transmission``), ``var[p] = Var(P)`` and
  ``var[op] = 2 Cov(g, P)`` with ``P`` the sum of the trait's ``ParentalGenetic``
  components (0 when there are none), each also as ``h2[<label>]`` (over ``Var(y)``);
  ``h2_direct = Var(g) / Var(y)``. ``v_nondirect = var[p] + var[op]`` (and ``h2_nondirect``) only
  when the trait has nothing else that is not direct (its components are ``Additive``,
  ``ParentalGenetic`` and ``Noise``): an environment along ancestry, say, belongs to the
  non-direct total by design, and its share there is not set here. ``pc_var`` and the other PC
  parts (``pc_direct``, ``pc_parental``, ...) are not filled, whatever ``pc_set``.

``snp_partition``: the true genic variance ``V_k = Σ 2 p (1 - p) b²`` of the trait's additive
effects at the sites of class ``k`` (causal sites outside every class are ignored). ``p`` is the
cohort's allele frequency at measurement with ``freq="current"`` (the default: it is what GREML
targets after drift, since the GRM is centered at the sample's frequencies), or the reference
frequency ``p0`` of the founders with ``freq="reference"``: ``var[<class>] = V_k``, ``h2[<class>] = V_k / Var(y)``, ``h2`` the sum, and
``enrichment[<class>] = (V_k / Σ V) / (m_k / Σ m)`` with ``m_k`` the class's polymorphic SNP count.

``var_e`` is never filled: what the residual absorbs depends on the components fitted.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.errors import MissingDataError
from ..cohort.impute import RDR_MIN_THETA_PERP
from .result import estimate_name

__all__ = ["COMPONENTS", "DEFAULT_DEPTH", "RDR_PC_SETS", "RDR_PC_FITS", "RDR_PC_FIT_MIN",
           "is_cohort", "cohort_inputs", "cohort_truth", "on_cohort", "pedigree_base",
           "rdr_matrices", "rdr_pcs",
           "rdr_theta_perp", "rdr_operator_inputs", "ldsc_on_cohort", "prscs_on_cohort"]

COMPONENTS = ("snp", "ibd", "pedigree", "rdr", "snp_partition")

#: ``pc_set=`` of the RDR fit, the default first (decision D-0083; module docstring).
RDR_PC_SETS = ("both", "parental", "proband")

#: ``pc_fit=`` of the RDR fit's PCA, the default first (decision D-0105; module docstring); a
#: `Cohort` (a reference fit set) is accepted too.
RDR_PC_FITS = ("held_out", "used")

#: Fewest members the held-out PCA fit set must hold: below it the unrelated held-out members give
#: way to all held-out members when those are more, and below it again the PCA falls back to the
#: members used (module docstring, "Which PCs").
RDR_PC_FIT_MIN = 100

#: Logged and warned by the randomized RDR fit on imputed parents with an explicit ``se="jackknife"``
#: (the default ``se="auto"`` uses the calibrated sandwich there).
RANDOMIZED_IMPUTED_SE_WARNING = (
    "rdr: the randomized engine's jackknife over blocks of sites understates the standard "
    "errors with imputed parents (about 0.3 to 0.6 of the spread of the estimates in "
    "simulations, worst for var[p]); the estimates are sound, but use se='sandwich' (the "
    "default, se='auto') for standard errors")

#: Rows of parental sums projected at a time (``falconer.rdr.parental_pcs``).
_PROJECT_ROWS = 1024

#: Generations of ancestry the pedigree matrix traces by default: kinship >= 1/64 (second
#: cousins, whose closest common ancestors are great-grandparents) is captured.
DEFAULT_DEPTH = 3


def is_cohort(x: Any) -> bool:
    return hasattr(x, "pop") and hasattr(x, "idx") and hasattr(x, "genotypes")


def _components(components) -> tuple[str, ...]:
    comps = (components,) if isinstance(components, str) else tuple(components)
    if not comps:
        raise ValueError("components must name at least one of " + ", ".join(COMPONENTS))
    for c in comps:
        if c not in COMPONENTS:
            raise ValueError(f"unknown component {c!r}; use {COMPONENTS}")
    if len(set(comps)) != len(comps):
        raise ValueError(f"components repeat: {comps}")
    return comps


def _split(trait: str) -> tuple[str, str | None]:
    if not isinstance(trait, str) or not trait:
        raise TypeError("greml(cohort, trait, ...): trait must be a trait name (or 'trait.component')")
    t, _, c = trait.partition(".")
    return t, (c or None)


def pedigree_base(cohort, depth: int) -> int | None:
    """Base generation for ``depth`` generations of ancestry above the cohort's earliest
    generation ``g0`` (None when that reaches the founders). The ancestors traced are those of
    generations ``g0 - 1`` (the parents, ``depth = 1``) to ``g0 - depth``, who are the founders
    of the pedigree kinship: the base generation is ``g0 - depth``."""
    depth = int(depth)
    if depth < 1:
        raise ValueError(f"depth must be >= 1 generation, got {depth}")
    base = min(cohort.generations) - depth
    return None if base <= 0 else base


def rdr_matrices(cohort, imputed=None, min_theta_perp: float | None = RDR_MIN_THETA_PERP,
                 n_threads: int | None = None):
    """``(cohort used, [GRM o, p, op], messages)``: the RDR matrices of a cohort from its true
    parents (``imputed=None``) or from a `ParentalImputation` with the information rule
    (`Cohort.rdr_grms`, which does the work, on ``n_threads``), and what was left out as one-line
    messages. The cohort-side half of every RDR fit; the fit itself is Falconer's."""
    if imputed is None:
        if min_theta_perp != RDR_MIN_THETA_PERP:
            raise TypeError("min_theta_perp= is used with imputed=")
        used, rdr = cohort.rdr_grms(n_threads=n_threads)
        msgs = []
        if used.n < cohort.n:
            msgs.append(f"rdr: {cohort.n - used.n} of {cohort.n} members lack parents with "
                        "genotypes and were left out")
        return used, rdr, msgs
    used, rdr = cohort.rdr_grms(imputed=imputed, min_theta_perp=min_theta_perp,
                                n_threads=n_threads)
    return used, rdr, [imputed.diagnostics["rdr_filter"]["message"]]


def rdr_theta_perp(used, imputed=None) -> np.ndarray:
    """``theta_perp`` of the members ``used`` by an RDR fit (the cohort `rdr_matrices`
    returns): 1 with true parents (the truth plug-in), else the imputation's own per member
    (NaN where its method does not report one), for the N_eff of the fit (`estimators.rdr`)."""
    from ._neff import truth_theta_perp

    if imputed is None:
        return truth_theta_perp(used.n)
    pos = np.full(used.pop.individuals.n, -1, dtype=np.int64)
    pos[np.asarray(imputed.individuals)] = np.arange(len(imputed.individuals))
    rows = pos[used.idx]
    if (rows < 0).any():
        raise ValueError("the imputation does not cover every member used")
    tp = imputed.theta_perp
    return np.full(used.n, np.nan) if tp is None else np.asarray(tp, dtype=np.float64)[rows]


def rdr_pc_set(pc_set: str | None, fit_rdr: bool) -> str:
    """``pc_set`` checked against the fit: None is the default (``"both"``); a value is used
    with the RDR fit alone (``components="rdr"``, or one ``rdr`` record)."""
    if pc_set is None:
        return RDR_PC_SETS[0]
    if not fit_rdr:
        raise ValueError("pc_set= is used with the RDR fit (components='rdr' alone)")
    if pc_set not in RDR_PC_SETS:
        raise ValueError(f"pc_set must be one of {RDR_PC_SETS}, got {pc_set!r}")
    return pc_set


def rdr_pcs(used, k: int, pc_set: str = "both", imputed=None, n_threads: int | None = None, *,
            cohort=None, pc_fit=None, info: dict | None = None):
    """``(pcs, direct_pcs)`` of the RDR fit (``falconer.rdr.fit``) on the members ``used`` (the
    cohort `rdr_matrices` returns): the leading ``k`` PCs by ``pc_set`` (module docstring).

    One Falconer PCA over the sites of the RDR matrices gives the probands' scores. Its fit set
    is ``pc_fit`` (module docstring, "Which PCs"): ``"held_out"`` (None, the default; decision
    D-0105) fits on members of ``cohort`` (the cohort ``used`` was drawn from, default ``used``
    itself) that are neither used, nor descendants of a member used, nor the identical twin of
    one, and projects the probands (``falconer.rdr.proband_pcs``); ``"used"`` fits on ``used``
    (the behavior before D-0105: every proband gets an in-sample score); a `Cohort` of the same
    population is an explicit fit set, refused if it holds a member used or a descendant. The
    parental PCs are ``falconer.rdr.parental_pcs`` of the true parents' genotype sums
    (``imputed=None``, every member used has both) or of ``imputed.g_par`` (a
    `ParentalImputation` whose members include ``used``), in blocks of rows. No PC arithmetic
    of its own. ``n_threads`` is the PCA's (`core.threads`). ``info``, a dict, receives
    ``pc_fit`` (``"held_out"``, ``"held_out_related"``, ``"used"``, ``"used_fallback"`` or
    ``"reference"``), ``n_pc_fit`` (the fit set's size) and, when the fit set is small, holds
    relatives or fell back to the members used, ``message`` (one line)."""
    from ._falconer import falconer

    if pc_set not in RDR_PC_SETS:
        raise ValueError(f"pc_set must be one of {RDR_PC_SETS}, got {pc_set!r}")
    sites = None if imputed is None else imputed.sites
    pca, C, out = _rdr_pca(used, int(k), sites, n_threads, cohort, pc_fit)
    if info is not None:
        info.update(out)
    if pc_set == "proband":
        return C, None
    fr = falconer("rdr")
    P = np.empty_like(C)
    if imputed is None:
        from ..cohort.genotypes import GenotypeView

        kept, mo, fa = used.with_parents()
        if kept.n != used.n:
            raise ValueError("parental PCs need both parents' genotypes for every member used")
        store = used.pop.genome
        for lo in range(0, used.n, _PROJECT_ROWS):
            hi = min(used.n, lo + _PROJECT_ROWS)
            S = (GenotypeView(store, mo[lo:hi]).dosages().astype(np.float64)
                 + GenotypeView(store, fa[lo:hi]).dosages())
            P[lo:hi] = fr.parental_pcs(pca, S)
    else:
        pos = np.full(used.pop.individuals.n, -1, dtype=np.int64)
        pos[np.asarray(imputed.individuals)] = np.arange(len(imputed.individuals))
        rows = pos[used.idx]
        if (rows < 0).any():
            raise ValueError("the imputation does not cover every member used")
        for lo in range(0, used.n, _PROJECT_ROWS):
            hi = min(used.n, lo + _PROJECT_ROWS)
            P[lo:hi] = fr.parental_pcs(pca, imputed.g_par[rows[lo:hi]])
    return (P, C) if pc_set == "both" else (P, None)


def _rdr_pca(used, k: int, sites, n_threads, cohort, pc_fit):
    """``(falconer PCAResult, (used.n, k) proband scores, info)`` by ``pc_fit`` (`rdr_pcs`)."""
    from ..cohort.genotypes import GenotypeView
    from ..cohort.grm import _falconer_geno
    from ..cohort.pca import falconer_pca
    from ..core.threads import resolve_threads
    from ._falconer import falconer

    if pc_fit is None:
        pc_fit = RDR_PC_FITS[0]
    if isinstance(pc_fit, str):
        if pc_fit not in RDR_PC_FITS:
            raise ValueError(f"pc_fit must be one of {RDR_PC_FITS} or a Cohort, got {pc_fit!r}")
    elif not is_cohort(pc_fit):
        raise TypeError(f"pc_fit must be one of {RDR_PC_FITS} or a Cohort")
    if isinstance(pc_fit, str) and pc_fit == "used":
        pca = falconer_pca(used.view(sites), k, n_threads=n_threads)
        return pca, pca.scores, {"pc_fit": "used", "n_pc_fit": int(used.n)}
    if not isinstance(pc_fit, str):                                   # a reference fit set
        ref = pc_fit
        if ref.pop is not used.pop:
            raise ValueError("pc_fit: the reference cohort must be of the population of the "
                             "members used")
        bad = int((~_held_out(ref, used)).sum())
        if bad:
            raise ValueError(f"pc_fit: the reference cohort holds {bad} members used, their "
                             "descendants or identical twins (decision D-0105); use "
                             "pc_fit='used' to fit on the members used")
        if ref.n <= k:
            raise ValueError(f"pc_fit: the reference cohort has {ref.n} members, too few for "
                             f"{k} PCs")
        pca = falconer_pca(ref.view(sites), k, n_threads=n_threads)
        C = np.empty((used.n, k))
        for lo in range(0, used.n, _PROJECT_ROWS):
            hi = min(used.n, lo + _PROJECT_ROWS)
            G = GenotypeView(used.pop.genome, used.idx[lo:hi], sites).dosages()
            C[lo:hi] = pca.project(G.astype(np.float64))
        return pca, C, _fit_info("reference", int(ref.n))
    # held out (D-0105): members of the cohort that are not used, nor descendants or identical
    # twins of the members used; the unrelated ones first (falconer.rdr.pc_fit_rows)
    from ..cohort.famimpute import family_graph

    src = used if cohort is None else cohort
    pos = np.full(used.pop.individuals.n, -1, dtype=np.int64)
    pos[src.idx] = np.arange(src.n)
    probands = pos[used.idx]
    if (probands < 0).any():
        raise ValueError("the members used must be members of the cohort")
    held = _held_out(src, used)
    fr = falconer("rdr")
    fam = family_graph(src)
    unrelated = np.asarray(fr.pc_fit_rows(fam, np.flatnonzero(~held)), dtype=np.int64)
    unrelated = unrelated[held[unrelated]]
    related = np.flatnonzero(held)
    if unrelated.size >= min(RDR_PC_FIT_MIN, related.size):
        fit, kind = unrelated, "held_out"
    else:
        fit, kind = related, "held_out_related"
    if fit.size < max(RDR_PC_FIT_MIN, k + 1):
        # nearly every member is a proband (imputed parents in a dense cohort): no fit set
        # without them; the in-sample fit, said in messages and diagnostics, and warned
        import warnings

        pca = falconer_pca(used.view(sites), k, n_threads=n_threads)
        msg = (f"rdr PCs: {fit.size} cohort member{'' if fit.size == 1 else 's'} held out (neither "
               f"used by the RDR fit nor their descendants), fewer than {RDR_PC_FIT_MIN}, so the PCA "
               "is fitted on the "
               "probands (in-sample scores, inflated along weak PCs; decision D-0105); pass "
               "pc_fit=<a reference Cohort> to fit without them, or pc_fit='used' to silence this")
        warnings.warn(msg, stacklevel=4)
        return pca, pca.scores, {"pc_fit": "used_fallback", "n_pc_fit": int(used.n),
                                 "message": msg}
    res = fr.proband_pcs(_falconer_geno(src.view(sites)), fam, probands, k, fit_rows=fit,
                         n_threads=resolve_threads(n_threads))
    return res.pca, np.asarray(res.scores, dtype=np.float64), _fit_info(kind, int(fit.size))


def _fit_info(kind: str, n: int) -> dict:
    """``info`` of `rdr_pcs`, with a message when the fit set holds relatives or is small."""
    out = {"pc_fit": kind, "n_pc_fit": n}
    notes = []
    if kind == "held_out_related":
        notes.append("relatives allowed, too few unrelated members held out")
    if n < RDR_PC_FIT_MIN:
        notes.append(f"under {RDR_PC_FIT_MIN} members")
    if notes:
        out["message"] = (f"rdr PCs: PCA fitted on {n} members without the probands "
                          f"({'; '.join(notes)})")
    return out


def _held_out(cohort, used) -> np.ndarray:
    """(cohort.n,) bool: members of ``cohort`` that may enter the PCA fit set of an RDR fit on
    ``used`` (decision D-0105): neither used, nor a descendant of a member used, nor an
    identical twin of one (they carry its transmissions), followed through the whole pedigree."""
    ind = cohort.pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    attrs = ind.attrs
    co = np.asarray(attrs["co_twin"]) if "co_twin" in attrs else None
    mz = (np.asarray(attrs["twin_mz"]) == 1) & (co >= 0) if co is not None else None
    bad = np.zeros(ind.n, dtype=bool)
    bad[used.idx] = True
    has_mo, has_fa = mo >= 0, fa >= 0
    mo0, fa0 = np.maximum(mo, 0), np.maximum(fa, 0)
    while True:
        new = bad | (has_mo & bad[mo0]) | (has_fa & bad[fa0])
        if mz is not None:
            new[co[mz & new]] = True
        if np.array_equal(new, bad):
            break
        bad = new
    return ~bad[cohort.idx]


def cohort_inputs(cohort, trait: str, components, covariates=None, pcs: int = 0,
                  depth: int = DEFAULT_DEPTH, partition=None, partition_options=None,
                  imputed=None, min_theta_perp: float | None = RDR_MIN_THETA_PERP,
                  n_threads: int | None = None):
    """``(cohort used, y, list of GRM, covariates or None, components, messages, partition)``
    (``partition``: the `GRMPartition` for ``"snp_partition"``, else None). ``imputed`` and
    ``min_theta_perp`` go with ``"rdr"`` (module docstring). ``n_threads`` is that of every
    matrix and PCA built here (`core.threads`)."""
    from ..cohort.records import GRM

    comps = _components(components)
    part = None
    if "snp_partition" in comps and comps != ("snp_partition",):
        raise ValueError("components 'snp_partition' stands alone: enrichment needs GRMs that "
                         "partition the SNPs")
    if "snp_partition" in comps and partition is None:
        raise ValueError("components='snp_partition' needs partition= (see "
                         "cohort.grm_partition)")
    if partition is not None and "snp_partition" not in comps:
        raise ValueError("partition= is used with components='snp_partition'")
    if "rdr" not in comps and (imputed is not None or min_theta_perp != RDR_MIN_THETA_PERP):
        raise ValueError("imputed= and min_theta_perp= are used with components='rdr'")
    t, c = _split(trait)
    messages: list[str] = []
    used = cohort
    grms = []
    if "rdr" in comps:
        used, rdr, msgs = rdr_matrices(cohort, imputed, min_theta_perp, n_threads)
        messages.extend(msgs)
    for comp in comps:
        if comp == "snp_partition":
            part = used.grm_partition(partition, **{"n_threads": n_threads,
                                                    **(partition_options or {})})
            grms.extend(part)
        elif comp == "snp":
            grms.append(used.grm(n_threads=n_threads))
        elif comp == "ibd":
            grms.append(GRM(2.0 * used.ibd_kinship().toarray(), 0, used.idx, "ibd"))
        elif comp == "pedigree":
            base = pedigree_base(used, depth)
            grms.append(GRM(2.0 * used.pedigree_kinship(base_generation=base).toarray(), 0,
                            used.idx, "pedigree"))
        else:
            grms.extend(rdr)
    y = used.phenotype(t, c)
    if np.isnan(y).any():
        raise MissingDataError(f"{trait!r} is undefined for {int(np.isnan(y).sum())} of the "
                               "cohort's members")
    X = used.design(covariates, pcs=pcs, n_threads=n_threads)
    return used, y, grms, X, comps, messages, part


def rdr_operator_inputs(cohort, trait: str, covariates=None, imputed=None,
                        min_theta_perp: float | None = RDR_MIN_THETA_PERP, n_blocks: int = 100,
                        n_threads: int | None = None):
    """``(cohort used, y, RDROperators, covariates or None, messages)``: the inputs of the
    randomized RDR fit, the members and rule of `rdr_matrices` with the matrices as genotype
    operators (`Cohort.rdr_operators`)."""
    if imputed is None:
        if min_theta_perp != RDR_MIN_THETA_PERP:
            raise TypeError("min_theta_perp= is used with imputed=")
        used, ops = cohort.rdr_operators(n_blocks=n_blocks, n_threads=n_threads)
        msgs = []
        if used.n < cohort.n:
            msgs.append(f"rdr: {cohort.n - used.n} of {cohort.n} members lack parents with "
                        "genotypes and were left out")
    else:
        used, ops = cohort.rdr_operators(imputed=imputed, min_theta_perp=min_theta_perp,
                                         n_blocks=n_blocks, n_threads=n_threads)
        msgs = [imputed.diagnostics["rdr_filter"]["message"]]
    t, c = _split(trait)
    y = used.phenotype(t, c)
    if np.isnan(y).any():
        raise MissingDataError(f"{trait!r} is undefined for {int(np.isnan(y).sum())} of the "
                               "cohort's members")
    X = used.design(covariates, pcs=0, n_threads=n_threads)
    return used, y, ops, X, msgs


def _partition_truth(cohort, trait: str, part, freq: str = "current") -> dict:
    if freq not in ("current", "reference"):
        raise ValueError(f"freq is 'current' or 'reference', got {freq!r}")
    T = cohort.truth(trait)
    sites, b = T.effects_A[trait]
    if freq == "reference":
        p0 = np.asarray(T.p0)[sites]
    else:                                  # in-sample frequency of the members used
        from ..traits.truth import _current_freq

        cohort.pop.require_genotypes(cohort.idx, "partition truth at current frequencies")
        p0 = _current_freq(cohort.pop.genome, cohort.idx, sites)
    pos = np.searchsorted(part.sites, sites)
    pos = np.minimum(pos, part.sites.size - 1)
    inside = part.sites[pos] == sites
    code = np.where(inside, part.codes[pos], -1)
    v = 2.0 * p0 * (1.0 - p0) * b * b
    V = np.array([float(v[code == k].sum()) for k in range(len(part))])
    var_y = T.var_y[trait]
    out: dict[str, float] = {"h2": float(V.sum()) / var_y}
    for k, lab in enumerate(part.labels):
        out[estimate_name("var", lab)] = float(V[k])
        out[estimate_name("h2", lab)] = float(V[k]) / var_y
        if V.sum() > 0:
            out[estimate_name("enrichment", lab)] = (V[k] / V.sum()) / (part.counts[k] / part.counts.sum())
    return out


def cohort_truth(cohort, trait: str, comps: Sequence[str], labels: Sequence[str],
                 partition=None, freq: str = "current") -> dict | None:
    """True values of the parameters whose true value is unambiguous (module docstring).
    ``freq`` (``"current"`` or ``"reference"``) is the allele frequency of the partition truth."""
    from ..traits.components.environmental import Noise
    from ..traits.components.genetic import Additive, ParentalGenetic
    from ..traits.components.relational import Causal, Transmission

    t, c = _split(trait)
    if c is not None:
        return None
    arch = cohort.pop.architecture.spec
    tr = arch[t]
    if tr.link is not None:
        return None
    if tuple(comps) == ("snp_partition",):
        return None if partition is None else _partition_truth(cohort, t, partition, freq)
    T = cohort.truth(t)
    var_y = T.var_y[t]
    var_A = T.var_A[t]
    out: dict[str, float] = {}
    genetic = [x for x in comps if x in ("snp", "ibd", "pedigree")]
    if "rdr" not in comps:
        out["h2"] = var_A / var_y
        if len(genetic) == 1:
            out[estimate_name("var", labels[0])] = var_A
            out[estimate_name("h2", labels[0])] = var_A / var_y
        return out
    if comps != ("rdr",):
        return None
    out[estimate_name("var", "o")], out[estimate_name("h2", "o")] = var_A, var_A / var_y
    out["v_direct"], out["h2_direct"] = var_A, var_A / var_y
    pg = [x for x in tr.components if isinstance(x, ParentalGenetic)]
    if any(isinstance(x, (Transmission, Causal)) for x in tr.components) or \
            any(x.parent != "both" for x in pg):
        # a Causal component can bring parental effects in through another trait: their
        # variance is not this trait's components' (audit batch 5, #28)
        return out
    P = [f"{t}.{x.name}" for x in pg]
    var_p = float(sum(T.covariance(a, b) for a in P for b in P))
    var_op = float(2.0 * sum(T.covariance(f"{t}.g_add", a) for a in P))
    for label, v in (("p", var_p), ("op", var_op)):
        out[estimate_name("var", label)] = v
        out[estimate_name("h2", label)] = v / var_y
    if all(isinstance(x, (Additive, ParentalGenetic, Noise)) for x in tr.components):
        # nothing else is non-direct (no environment along ancestry, no fixed effect)
        out["v_nondirect"], out["h2_nondirect"] = var_p + var_op, (var_p + var_op) / var_y
    return out


def on_cohort(fn, cohort, trait, components, *, covariates=None, truth=None, pcs: int = 0,
              depth: int = DEFAULT_DEPTH, partition=None, partition_options=None,
              partition_freq: str = "current", pass_counts: bool = False, imputed=None,
              min_theta_perp: float | None = RDR_MIN_THETA_PERP, pc_set: str | None = None,
              pc_fit=None, **kwargs):
    """``fn(y, grms, ...)`` on a cohort's phenotype and relationship matrices (``greml``,
    ``he``), with the truth attached (module docstring)."""
    import time

    t0 = time.time()
    comps = _components(("snp",) if components is None else components)
    fit_rdr = comps == ("rdr",)
    pc_set = rdr_pc_set(pc_set, fit_rdr)
    if pc_fit is not None and not fit_rdr:
        raise ValueError("pc_fit= is used with the RDR fit (components='rdr' alone)")
    engine = kwargs.pop("engine", "exact")
    # the RDR fit takes the PCs apart from the other covariates (their variance goes to the
    # totals), so they are computed here, on the members used
    n_threads = kwargs.get("n_threads")
    if engine == "randomized":
        # the RDR matrices as genotype operators (no n x n matrix); `he` checked the options
        used, y, grms, X, messages = rdr_operator_inputs(
            cohort, trait, covariates, imputed, min_theta_perp, kwargs.pop("n_blocks", 100),
            n_threads)
        part = None
        labels = list(grms.names)
    else:
        used, y, grms, X, comps, messages, part = cohort_inputs(
            cohort, trait, comps, covariates, 0 if fit_rdr else pcs, depth, partition,
            partition_options, imputed, min_theta_perp, n_threads)
        labels = [g.label for g in grms]
    P = D = None
    pc_info: dict = {}
    if fit_rdr and pcs:
        P, D = rdr_pcs(used, int(pcs), pc_set, imputed, n_threads, cohort=cohort, pc_fit=pc_fit,
                       info=pc_info)
        if "message" in pc_info:
            messages.append(pc_info.pop("message"))
    t_build = time.time() - t0
    if truth is None:
        truth = cohort_truth(used, trait, comps, labels, part, partition_freq)
    elif truth is False:
        truth = None
    if part is not None and pass_counts:
        kwargs["snp_counts"] = "n_sites"
    if fit_rdr:
        from .rdr import RDR_METHODS, rdr

        method = {v: k for k, v in RDR_METHODS.items()}[fn.__name__]
        res = rdr(y, grms, method=method, pcs=P, direct_pcs=D, covariates=X, truth=truth,
                  theta_perp=rdr_theta_perp(used, imputed), **kwargs)
    else:
        res = fn(y, grms, covariates=X, truth=truth, **kwargs)
    if engine == "randomized" and imputed is not None and res.diagnostics.get("se") == "jackknife":
        import warnings

        warnings.warn(RANDOMIZED_IMPUTED_SE_WARNING, stacklevel=3)
        messages.append(RANDOMIZED_IMPUTED_SE_WARNING)
    res.messages[:0] = messages
    res.timing["relationship_matrices"] = t_build
    res.diagnostics.update(trait=trait, components=labels, n_cohort=cohort.n,
                           n_used_cohort=used.n)
    if "pedigree" in comps:
        res.diagnostics["pedigree_depth"] = int(depth)
    if "rdr" in comps:
        res.diagnostics["rdr"] = ({"parents": "true"} if imputed is None else
                                  {"parents": imputed.method,
                                   **imputed.diagnostics["rdr_filter"]})
        if fit_rdr and pcs:
            res.diagnostics["rdr"]["pc_set"] = pc_set
            res.diagnostics["rdr"].update(pc_info)
    return res


# -- LDSC and PRS-CS on cohorts: the records are built here ---------------------------------------

def _gwas(cohort, trait: str, design: str, covariates, pcs: int, n_threads: int | None = None):
    """The GWAS a summary-statistic method (LDSC, PRS-CS) reads: a plain `SumStats` whose ``n``
    is the sample size those methods assume. For ``"sib_difference"`` that is the population-
    equivalent N_eff of each site, ``Var(y) / (se^2 2 f (1 - f))`` (the unrelated sample whose
    GWAS has the same standard error; Tan et al.'s unit), not the number of people used, which
    overstates it about threefold for sibling pairs (audit batch 5, #3). ``"trio"`` returns
    direct and parental statistics and is refused."""
    from dataclasses import replace

    if design == "trio":
        raise ValueError("LDSC and PRS-CS on a cohort take design='population' or "
                         "'sib_difference'; a trio GWAS has direct and parental effects (run "
                         "cohort.gwas(..., design='trio') and pass its .direct with its N_eff)")
    t, c = _split(trait)
    ss = cohort.gwas(t, component=c, design=design, covariates=covariates, pcs=pcs,
                     n_threads=n_threads)
    if design == "sib_difference":
        y = cohort.phenotype(t, c)
        var_y = float(np.nanvar(y, ddof=1))
        het = 2.0 * ss.freq * (1.0 - ss.freq)
        with np.errstate(divide="ignore", invalid="ignore"):
            n = var_y / (ss.se * ss.se * het)
        ok = np.isfinite(n) & (n > 0)
        if not ok.any():
            raise ValueError("sib_difference GWAS: no site has a finite standard error")
        ss = replace(ss, n=np.where(ok, n, np.median(n[ok])))
    return ss


def _h2_truth(cohort, trait: str) -> dict | None:
    """``{"h2": Var(g_add)/Var(y)}`` of the GWAS cohort for a trait without a link and without a
    component, else None (on a liability scale the observed-scale target is ambiguous)."""
    t, c = _split(trait)
    if c is not None or cohort.pop.architecture.spec[t].link is not None:
        return None
    return {"h2": float(cohort.truth(t).h2[t])}


def ldsc_on_cohort(fn, cohort, traits, *, reference=None, window_cm: float = 1.0,
                   design: str = "population", covariates=None, pcs: int = 0, truth=None, **kwargs):
    """``fn(sumstats, ld, ...)`` (``ldsc_h2``) or ``fn(sumstats_1, sumstats_2, ld, ...)``
    (``ldsc_rg``) on a cohort: the GWAS of each trait in ``traits`` (one name, or two) is run on
    the cohort (``design``, ``covariates``, ``pcs`` as `Cohort.gwas`), and the LD Scores are those
    of ``reference`` (`Cohort.ld_scores`, ``window_cm``; default the cohort itself), or the
    `LDScores` record ``reference`` is. ``truth=None`` fills ``h2`` for ``ldsc_h2`` (see
    `_h2_truth`), ``False`` leaves the truth out, a dict is used as given."""
    from ..cohort.records import LDScores

    names = (traits,) if isinstance(traits, str) else tuple(traits)
    ld = reference if isinstance(reference, LDScores) else \
        (cohort if reference is None else reference).ld_scores(window_cm=window_cm,
                                                               n_threads=kwargs.get("n_threads"))
    ss = [_gwas(cohort, n, design, covariates, pcs, kwargs.get("n_threads")) for n in names]
    if truth is None and len(names) == 1:
        truth = _h2_truth(cohort, names[0])
    elif truth is False:
        truth = None
    res = fn(*ss, ld, truth=truth, **kwargs)
    res.diagnostics.update(trait=names[0] if len(names) == 1 else list(names), n_cohort=cohort.n,
                           design=design, n_reference=getattr(ld, "n_ref", None))
    return res


def prscs_on_cohort(fn, cohort, trait: str, *, reference=None, block_cm: float = 1.0,
                    design: str = "population", covariates=None, pcs: int = 0, **kwargs):
    """``fn(sumstats, ld_blocks, ...)`` (``prscs``) on a cohort: the GWAS of ``trait`` on the
    cohort, the LD blocks (``block_cm``) of ``reference`` (default the cohort itself), or the
    `LDBlocks` record ``reference`` is."""
    from ..cohort.records import LDBlocks

    blocks = reference if isinstance(reference, LDBlocks) else \
        (cohort if reference is None else reference).ld_blocks(block_cm=block_cm)
    return fn(_gwas(cohort, trait, design, covariates, pcs, kwargs.get("n_threads")), blocks,
              **kwargs)
