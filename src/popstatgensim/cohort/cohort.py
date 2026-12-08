"""Cohorts: who is sampled from a population (design section 10).

A `Cohort` is a population plus an ordered set of distinct global indices. Everything about the
sampled individuals is one attribute away: phenotypes and components (`Cohort.phenotype`),
attributes (`Cohort.attr`), a lazy genotype matrix (`Cohort.genotypes`, a `GenotypeView`), the
truth (`Cohort.truth`) and relative pairs (`Cohort.pairs`). Selection returns new cohorts
(`subset`, `sample`, `where`, `ascertain`, `unrelated`, `with_parents`), and the analysis
functions are forwarded with the cohort's pedigree information filled in (`grm`, `gwas` with its
family designs, `ld_scores`, `ld_blocks`, `pca`, `ibd_kinship`, `pedigree_kinship`).

Positions and indices: ``cohort.idx[k]`` is the global index of the cohort's ``k``-th member;
methods that return pairs or take selections use positions ``0..n-1`` in the cohort.

Randomness: `sample` and `ascertain` take an optional ``seed`` or ``rng``. Without either they
draw from the population's stream ``("cohort:sample", n, k)`` / ``("cohort:ascertain", n)``, so
they are reproducible and **repeated calls return the same draw**; pass a different ``seed``
(or an ``rng``) for independent draws.

Genotypes of generations the population no longer keeps (see ``Population(keep_genotypes=)``)
cannot be read: `genotypes` and `view` raise a message naming ``keep_genotypes``, and
`with_parents` leaves out members whose parents' genotypes are gone and logs how many.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from ..core.errors import MissingDataError
from .genotypes import GenotypeView
from .impute import RDR_MIN_THETA_PERP

if TYPE_CHECKING:
    from .gwas import TrioSumStats
    from .records import SumStats

__all__ = ["Cohort"]

log = logging.getLogger(__name__)

#: Attributes that are categorical when used as covariates (expanded to indicator columns).
CATEGORICAL = ("deme", "generation")


class Cohort:
    """An ordered set of distinct individuals of a population.

    Parameters
    ----------
    pop : Population
    idx : (n,) int array
        Distinct global indices, in cohort order.

    Attributes
    ----------
    pop : Population
    idx : (n,) int64, read-only
    """

    def __init__(self, pop, idx) -> None:
        a = np.asarray(idx)
        if a.ndim != 1:
            raise ValueError("idx must be a 1-d array of global indices")
        if a.size and a.dtype.kind not in "iu":
            raise TypeError("idx must hold integer global indices")
        a = a.astype(np.int64)
        n_all = pop.individuals.n
        if a.size and (a.min() < 0 or a.max() >= n_all):
            raise IndexError(f"global index out of range [0, {n_all})")
        if np.unique(a).shape[0] != a.shape[0]:
            raise ValueError("a cohort's individuals must be distinct")
        a.setflags(write=False)
        self.pop = pop
        self.idx = a
        self._view: GenotypeView | None = None
        self._ascertainment = None

    # -- basics ---------------------------------------------------------------------------------

    @property
    def ascertainment(self):
        """The `AscertainmentRecord` of the draw that made this cohort (`Cohort.ascertain` with a
        design or a probability, `sampling.sample_cohort`), or None. Counts and the design, never
        individuals; exports write it next to the cohort. A cohort derived from this one
        (`subset`, `where`, `sample`, ...) has none: its members are not those of the draw."""
        a = self._ascertainment
        if a is not None and not hasattr(a, "info"):       # an AscertainmentResult: record lazily
            a = self._ascertainment = a.to_record(self.pop)
        return a

    @property
    def n(self) -> int:
        """Number of members."""
        return int(self.idx.shape[0])

    def __len__(self) -> int:
        return self.n

    @property
    def generations(self) -> list[int]:
        """Generations the members belong to, sorted."""
        return sorted(set(np.asarray(self.pop.individuals.generation)[self.idx].tolist()))

    def __repr__(self) -> str:
        return f"Cohort(n={self.n}, generations={self.generations})"

    def phenotype(self, trait: str, component: str | None = None) -> np.ndarray:
        """(n,) float64 value of a trait (``component=None``: its observed value) or component."""
        return self.pop.values.get(trait, component, individuals=self.idx)

    def attr(self, name: str) -> np.ndarray:
        """(n,) values of ``"sex"``, ``"deme"``, ``"generation"``, ``"mother"``, ``"father"``,
        ``"union"`` or an extra attribute (``"x"``, ``"ancestry_<deme>"``, ...)."""
        ind = self.pop.individuals
        if name in ("sex", "deme", "generation", "mother", "father", "union"):
            return np.asarray(getattr(ind, name))[self.idx]
        attrs = ind.attrs
        if name not in attrs:
            raise MissingDataError(f"no attribute {name!r}; attributes: "
                                   f"{['sex', 'deme', 'generation', 'mother', 'father', 'union', *attrs]}")
        return np.asarray(attrs[name])[self.idx]

    @property
    def genotypes(self) -> GenotypeView:
        """The members' genotypes at every site, as a lazy `GenotypeView` (made once)."""
        if self._view is None:
            self._require("the cohort's genotypes")
            self._view = GenotypeView(self.pop.genome, self.idx)
        return self._view

    def _require(self, what: str) -> None:
        check = getattr(self.pop, "require_genotypes", None)
        if check is not None:
            check(self.idx, what)

    def view(self, sites=None) -> GenotypeView:
        """A `GenotypeView` of the members at ``sites`` (global site indices; default all)."""
        if sites is None:
            return self.genotypes
        self._require("the cohort's genotypes")
        return GenotypeView(self.pop.genome, self.idx, sites)

    def truth(self, trait=None, *, relatives=(), current_freq: bool = False):
        """The true variance decomposition of the members (`traits.Truth`)."""
        return self.pop.truth(self.idx, trait, relatives=relatives, current_freq=current_freq)

    # -- selection ------------------------------------------------------------------------------

    def _positions(self, which) -> np.ndarray:
        if isinstance(which, slice):
            return np.arange(self.n, dtype=np.int64)[which]
        a = np.asarray(which)
        if a.dtype == bool:
            if a.shape != (self.n,):
                raise ValueError(f"a boolean selection must have shape ({self.n},)")
            return np.flatnonzero(a)
        if a.size and a.dtype.kind not in "iu":
            raise TypeError("select members by positions (ints), a boolean mask or a slice")
        a = a.astype(np.int64).reshape(-1)
        if a.size and (a.min() < -self.n or a.max() >= self.n):
            raise IndexError(f"position out of range for a cohort of {self.n}")
        return np.where(a < 0, a + self.n, a)

    def subset(self, which) -> "Cohort":
        """Members at positions ``which`` (ints, a boolean mask or a slice), in that order."""
        return Cohort(self.pop, self.idx[self._positions(which)])

    def where(self, mask) -> "Cohort":
        """Members where the boolean ``mask`` (n,) is true, in cohort order."""
        mask = np.asarray(mask)
        if mask.dtype != bool:
            raise TypeError("where() takes a boolean mask; use subset() for positions")
        return self.subset(mask)

    def _rng(self, rng, seed, stream: str, *key: int) -> np.random.Generator:
        if rng is not None and seed is not None:
            raise ValueError("give seed= or rng=, not both")
        if rng is not None:
            return rng
        if seed is not None:
            return np.random.default_rng(seed)
        return self.pop.streams.get(stream, *key)

    def sample(self, n: int, rng: np.random.Generator | None = None, *,
               seed: int | None = None) -> "Cohort":
        """``n`` members drawn without replacement (kept in cohort order).

        Without ``seed`` or ``rng`` the draw comes from the population's stream
        ``("cohort:sample", cohort size, n)``: reproducible, and **repeated calls return the same
        draw**. Pass ``seed=`` (any int) or an ``rng`` for a different or independent draw.
        """
        n = int(n)
        if not 0 <= n <= self.n:
            raise ValueError(f"cannot sample {n} of {self.n} members")
        rng = self._rng(rng, seed, "cohort:sample", self.n, n)
        return self.subset(np.sort(rng.choice(self.n, size=n, replace=False)))

    def ascertain(self, prob, rng: np.random.Generator | None = None, *,
                  seed: int | None = None) -> "Cohort":
        """Keep each member independently with probability ``prob`` ((n,) array, a scalar, or a
        callable of the cohort returning one), e.g. ``lambda c: c.phenotype("y") > 1``; or draw
        the members by a design of the stage language (`cohort.ascertainment.Ascertainment` or
        its dict), run on this cohort as its universe.

        A probability is the one-stage design with an ``identity`` link and a value per member,
        drawn with per-person numbers (`cohort.ascertainment`): each person of the population
        has a fixed number, so a member keeps its draw in any cohort it belongs to. Without
        ``seed`` or ``rng`` the numbers come from the population's stream
        ``"cohort:ascertain"``: reproducible, and **repeated calls return the same draw**. Pass
        ``seed=`` (any int) or an ``rng`` for a different or independent draw. A design draws
        from the population's streams (or ``seed``).
        """
        from collections.abc import Mapping

        from .ascertainment import (Ascertainment, Stage, Values, _FixedStreams,
                                    ascertain)

        if isinstance(prob, (Ascertainment, Mapping)):
            if rng is not None:
                raise ValueError("a design draws from streams; give seed=, not rng=")
            res = ascertain(self.pop, prob, seed=seed, universe=self.idx)
            out = Cohort(self.pop, res.members)
            out._ascertainment = res
            return out
        p = prob(self) if callable(prob) else prob
        p = np.broadcast_to(np.asarray(p, dtype=np.float64), (self.n,))
        if not np.all((p >= 0) & (p <= 1)):
            raise ValueError("ascertainment probabilities must lie in [0, 1]")
        rng = self._rng(rng, seed, "cohort:ascertain")
        design = Ascertainment(name="ascertain", stages=(
            Stage(name="ascertain", link="identity", terms=(Values(values=p),)),))
        res = ascertain(self.pop, design, universe=self.idx, streams=_FixedStreams(rng))
        out = Cohort(self.pop, res.members)
        out._ascertainment = res
        return out

    def unrelated(self, max_kinship: float = 0.05, *, base_generation="auto") -> "Cohort":
        """A large subset in which no pair has pedigree kinship above ``max_kinship``.

        Greedy on the sparse pedigree kinship matrix (`pedigree_kinship`): members are visited
        in order of their number of relatives above the threshold (fewest first, ties in cohort
        order); each visited member not yet excluded is kept and its relatives are excluded.

        ``base_generation="auto"`` traces kinship only as far back as matters for the
        threshold: a pair whose closest common ancestors are ``d`` generations up has kinship at
        most ``2^-(2d-1)``, so ancestors more than ``ceil((1 - log2(max_kinship)) / 2)``
        generations above the cohort's earliest generation are treated as unrelated founders.
        This keeps the matrix sparse in deep pedigrees; pass ``None`` for exact kinship relative
        to the founders.
        """
        if self.n == 0:
            return self
        phi = self.pedigree_kinship(base_generation=self._base(base_generation, max_kinship))
        phi = phi.tocoo()
        off = (phi.row != phi.col) & (phi.data > max_kinship)
        r, c = phi.row[off], phi.col[off]
        import scipy.sparse as sp

        adj = sp.csr_matrix((np.ones(r.size, np.int8), (r, c)), shape=(self.n, self.n))
        deg = np.diff(adj.indptr)
        removed = np.zeros(self.n, dtype=bool)
        keep = np.zeros(self.n, dtype=bool)
        for i in np.argsort(deg, kind="stable"):
            if removed[i]:
                continue
            keep[i] = True
            removed[i] = True
            removed[adj.indices[adj.indptr[i]:adj.indptr[i + 1]]] = True
        return self.where(keep)

    def _base(self, base_generation, max_kinship: float):
        if base_generation != "auto":
            return base_generation
        if not 0 < max_kinship < 0.5:
            return None
        depth = math.ceil((1.0 - math.log2(max_kinship)) / 2.0)
        g0 = min(self.generations) if self.n else 0
        base = g0 - depth - 1
        return None if base < 0 else base

    def pairs(self, kind) -> np.ndarray:
        """(n_pairs, 2) int64 positions of the member pairs of a relationship class.

        ``kind`` is a relation of `population.relations` (``"full_siblings"``,
        ``"parent_offspring"``, ``"first_cousins"``, ...), or a
        `theory.relatives.PathSignature`; pairs are in that class's order (e.g. (parent, child)).
        """
        from ..population.relations import enumerate_relation

        glob = enumerate_relation(self.pop.pedigree, kind, self.idx)
        pos = self._lookup()
        return np.ascontiguousarray(pos[glob]) if glob.size else np.zeros((0, 2), np.int64)

    def _lookup(self) -> np.ndarray:
        pos = np.full(self.pop.individuals.n, -1, dtype=np.int64)
        pos[self.idx] = np.arange(self.n, dtype=np.int64)
        return pos

    def with_parents(self) -> tuple["Cohort", np.ndarray, np.ndarray]:
        """The members whose two parents are known and still have genotypes, with their
        mothers' and fathers' global indices (aligned with the returned cohort's rows)."""
        ind = self.pop.individuals
        par = ind.parents_of(self.idx)
        ok = (par[:, 0] >= 0) & (par[:, 1] >= 0)
        if ok.any():
            store = self.pop.genome
            avail = np.array([store.has_genotypes(ind.generation_slice(g))
                              for g in range(ind.n_generations)])
            gen = np.asarray(ind.generation)
            safe = np.maximum(par, 0)
            have = ok & avail[gen[safe[:, 0]]] & avail[gen[safe[:, 1]]]
            lost = int((ok & ~have).sum())
            if lost:
                text = getattr(self.pop, "_retention_text", lambda: "see keep_genotypes")()
                log.warning("with_parents: %d of %d members are left out because their parents' "
                            "genotypes are no longer kept (%s)", lost, self.n, text)
            ok = have
        kept = self.where(ok)
        return kept, np.ascontiguousarray(par[ok, 0]), np.ascontiguousarray(par[ok, 1])

    def family(self, by: str = "sibship") -> np.ndarray:
        """(n,) int64 family labels: members with the same parents (``"sibship"``), mother or
        father share a label; members without both parents get -1. Labels are dense."""
        par = self.pop.individuals.parents_of(self.idx)
        has = (par[:, 0] >= 0) & (par[:, 1] >= 0)
        key = {"sibship": par[:, 0] * np.int64(self.pop.individuals.n) + par[:, 1],
               "mother": par[:, 0], "father": par[:, 1]}.get(by)
        if key is None:
            raise ValueError("by must be 'sibship', 'mother' or 'father'")
        out = np.full(self.n, -1, dtype=np.int64)
        if has.any():
            out[has] = np.unique(key[has], return_inverse=True)[1].reshape(-1)
        return out

    # -- covariates -----------------------------------------------------------------------------

    def design(self, covariates=None, *, pcs: int = 0,
               n_threads: int | None = None) -> np.ndarray | None:
        """(n, q) covariate matrix (no intercept), or None.

        ``covariates`` is an (n, q) array, or a name or list of names: ``"deme"`` and
        ``"generation"`` become indicator columns (one level dropped), other names
        (``"sex"``, ``"x"``, ``"ancestry_<deme>"``, ...) numeric columns, and
        ``"trait"`` / ``"trait.component"`` the stored values. ``pcs`` appends the leading
        principal components of the members' genotypes (`cohort.pca` on ``n_threads``, ``None``:
        the environment's, `core.threads`). Constant columns are dropped.
        """
        cols = []
        if covariates is not None:
            if isinstance(covariates, str):
                covariates = [covariates]
            arr = None if isinstance(covariates, (list, tuple)) else np.asarray(covariates, float)
            if arr is not None:
                cols.append(arr.reshape(self.n, -1))
            else:
                for name in covariates:
                    cols.append(self._covariate(name))
        if pcs:
            from .pca import pca

            cols.append(pca(self.genotypes, k=int(pcs), n_threads=n_threads).scores)
        if not cols:
            return None
        X = np.column_stack(cols).astype(np.float64)
        if X.shape[0] != self.n:
            raise ValueError(f"covariates must have {self.n} rows")
        X = X[:, X.std(axis=0) > 0]
        return X if X.shape[1] else None

    def _covariate(self, name: str) -> np.ndarray:
        if name in CATEGORICAL:
            v = self.attr(name)
            levels = np.unique(v)
            return (v[:, None] == levels[None, 1:]).astype(np.float64).reshape(self.n, -1)
        try:
            return np.asarray(self.attr(name), dtype=np.float64)[:, None]
        except MissingDataError:
            trait, _, comp = name.partition(".")
            if self.pop.values.has(trait, comp or None):
                return self.phenotype(trait, comp or None)[:, None]
            raise

    # -- analyses -------------------------------------------------------------------------------

    def grm(self, **options):
        """`cohort.grm` of the members' genotypes (a `GRM` labeled ``"snp"``)."""
        from .grm import grm

        return grm(self.genotypes, **options)

    def grm_partition(self, partition, **options):
        """`cohort.partition.grm_partition` of the members' genotypes: one GRM per class of a
        site partition (``partition`` has one entry per site of ``cohort.genotypes``)."""
        from .partition import grm_partition

        return grm_partition(self.genotypes, partition, **options)

    def rdr_grms(self, imputed=None, *, min_theta_perp: float | None = RDR_MIN_THETA_PERP,
                 **options):
        """The three RDR relationship matrices (`cohort.grm.rdr_grms`).

        Without ``imputed``: of the members whose parents have genotypes (`with_parents`), from
        those true parental genotypes. With ``imputed`` (a `ParentalImputation` of this cohort,
        from `impute_parental`): of the members the imputation covers, from its imputed parental
        sums, leaving out the members whose imputation knows almost nothing about their parents
        beyond their own genotype (``theta_perp < min_theta_perp``; decisions D-0065 and D-0068,
        see `cohort.impute`). Returns ``(cohort_used, [GRM o, p, op])``.

        Parameters
        ----------
        imputed : ParentalImputation, optional
        min_theta_perp : float or None
            ``imputed`` only. Default 0.02, the same threshold as Falconer's RDR path; None keeps
            every imputed member. The number left out, by method, goes to the log and to
            ``imputed.diagnostics["rdr_filter"]``. A member with no ``theta_perp`` is kept.
        **options : `cohort.grm.rdr_grms` options (``backend``, ``block_size``, ``n_threads``,
            ``dtype``, ``labels``)
        """
        from .grm import rdr_grms, rdr_grms_from_sums

        if imputed is not None:
            if not np.array_equal(imputed.individuals, self.idx):
                raise ValueError("imputed is not an imputation of this cohort's members")
            flt = imputed.rdr_filter(min_theta_perp)
            imputed.diagnostics["rdr_filter"] = {k: v for k, v in flt.items() if k != "keep"}
            log.info("%s", flt["message"])
            if flt["n_imputed"] and not flt["n_kept"]:
                raise ValueError(flt["message"] + "; none is left (min_theta_perp=None keeps "
                                 "them)")
            if not flt["n_imputed"]:
                raise MissingDataError("the imputation covers no member")
            keep = np.flatnonzero(flt["keep"])
            kept = self.subset(keep)
            return kept, rdr_grms_from_sums(kept.view(imputed.sites), imputed.g_par[keep],
                                            **options)
        kept, mo, fa = self.with_parents()
        if kept.n == 0:
            raise MissingDataError("no member has both parents with genotypes")
        store = self.pop.genome
        return kept, rdr_grms(kept.genotypes, GenotypeView(store, mo), GenotypeView(store, fa),
                              **options)

    @overload
    def gwas(self, trait: str, *, component: str | None = None,
             design: Literal["population", "sib_difference"] = "population", covariates=None,
             pcs: int = 0, sites=None, block_size: int | None = None,
             backend: str = "falconer", n_threads: int | None = None) -> "SumStats": ...

    @overload
    def gwas(self, trait: str, *, component: str | None = None, design: Literal["trio"],
             covariates=None, pcs: int = 0, sites=None, block_size: int | None = None,
             backend: str = "falconer", n_threads: int | None = None) -> "TrioSumStats": ...

    def gwas(self, trait: str, *, component: str | None = None, design: str = "population",
             covariates=None, pcs: int = 0, sites=None, block_size: int | None = None,
             backend: str = "falconer", n_threads: int | None = None):
        """Per-site association of a trait (`cohort.gwas`), with the family design filled in.

        Parameters
        ----------
        trait, component : the phenotype regressed (component None: the observed value)
        design : {"population", "sib_difference", "trio"}
            ``"sib_difference"`` takes full-sibship labels from the pedigree (members without
            parents or without a sibling in the cohort carry no information and are dropped);
            ``"trio"`` uses the members with both parents' genotypes (`with_parents`) and their
            parents' genotypes.
        covariates, pcs : see `design`
        sites : global site indices, optional (default all)
        block_size : sites per block of the native backend
        backend : {"falconer", "native", "auto"}
            Falconer's kernel on the packed genotypes (default; Falconer is optional and a
            missing install raises `OptionalDependencyError`), the numpy reference, or Falconer
            when installed and numpy otherwise. Same results to about 1e-13.
        n_threads : threads of Falconer's kernel (``None``: the environment's, `core.threads`)
        """
        from .gwas import gwas

        label = trait if component is None else f"{trait}.{component}"
        if design == "trio":
            kept, mo, fa = self.with_parents()
            if kept.n == 0:
                raise MissingDataError("design='trio' needs members whose parents have genotypes")
            store = self.pop.genome
            X = kept.design(covariates, pcs=pcs, n_threads=n_threads)
            return gwas(kept.view(sites), kept.phenotype(trait, component), covariates=X,
                        design="trio", mother=GenotypeView(store, mo, sites),
                        father=GenotypeView(store, fa, sites), trait=label, block_size=block_size,
                        backend=backend, n_threads=n_threads)
        X = self.design(covariates, pcs=pcs, n_threads=n_threads)
        family = self.family("sibship") if design == "sib_difference" else None
        return gwas(self.view(sites), self.phenotype(trait, component), covariates=X,
                    design=design, family=family, trait=label, block_size=block_size,
                    backend=backend, n_threads=n_threads)

    def ld_scores(self, *, window_cm: float = 1.0, annot=None, annot_names=None,
                  backend: str = "auto", n_threads: int | None = None, sites=None,
                  block_size: int | None = None):
        """LD Scores of the members as a reference panel.

        ``backend="auto"`` uses Falconer's kernel when Falconer is installed
        (`estimators.ld_scores`) and the native streaming implementation (`cohort.ld_scores`)
        otherwise; ``"falconer"`` or ``"native"`` force one. Both return the same record,
        following Falconer's (LDSC's) conventions: sites without a score (monomorphic in the
        panel) are left out, and ``m_common`` counts sites with MAF > 5%.
        """
        view = self.view(sites)
        if backend == "auto":
            import importlib.util

            backend = "falconer" if importlib.util.find_spec("falconer") else "native"
        if backend == "falconer":
            from ..estimators.ldsc import ld_scores

            return ld_scores(view, window_cm=window_cm, annot=annot, annot_names=annot_names,
                             backend="falconer", n_threads=n_threads)
        if backend != "native":
            raise ValueError(f"backend must be 'auto', 'falconer' or 'native', got {backend!r}")
        from .ld import ld_scores_arrays
        from .records import LDScores

        res = ld_scores_arrays(view, window_cm=window_cm, annot=annot, block_size=block_size)
        poly = res["poly"]
        if not poly.any():
            raise ValueError("no site got an LD Score (all monomorphic?)")
        one = annot is None or np.ndim(annot) == 1
        A = np.ones((view.m, 1)) if annot is None else np.asarray(annot, dtype=np.float64)
        A = A[:, None] if A.ndim == 1 else A
        # Falconer's arithmetic: frequency of the other allele, then min(f, 1 - f); a site at
        # exactly 5% then falls on the same side of "> 0.05" in both backends
        two_n = 2 * view.n
        f = (two_n - np.rint(np.asarray(view.freq) * two_n)) / two_n
        maf = np.minimum(f, 1.0 - f)
        m_total = A[poly].sum(axis=0)
        m_common = A[poly & (maf > 0.05)].sum(axis=0)
        l2 = res["l2"]
        l2 = (l2[:, 0] if l2.ndim == 2 else l2) if one else l2
        if one:
            return LDScores(site=view.sites[poly], l2=l2[poly], m_total=float(m_total[0]),
                            m_common=float(m_common[0]), window_cm=window_cm, n_ref=view.n,
                            annot_names=None if annot_names is None else list(annot_names))
        return LDScores(site=view.sites[poly], l2=l2[poly], m_total=m_total, m_common=m_common,
                        window_cm=window_cm, n_ref=view.n,
                        annot_names=None if annot_names is None else list(annot_names))

    def ld_blocks(self, *, sites=None, **options):
        """`cohort.ld_blocks` of the members as a reference panel."""
        from .ld import ld_blocks

        return ld_blocks(self.view(sites), **options)

    def pca(self, k: int = 10, **options):
        """`cohort.pca` of the members' genotypes."""
        from .pca import pca

        return pca(self.genotypes, k, **options)

    def plot_pca(self, color_by=None, *, pcs=(1, 2), pca=None, family_by: str = "sibship",
                 n_families: int = 8, pca_options: dict | None = None, **plot_options):
        """Scatter plot of the members' genotype principal components, colored by ``color_by``.

        ::

            cohort.plot_pca("generation")                    # ordered: one step per generation
            cohort.plot_pca("subpopulation", pcs=[(1, 2), (3, 4)])
            cohort.plot_pca("family")                        # one color per sibship
            cohort.plot_pca("y")                             # a trait (continuous), or "y.additive"
            fig = cohort.plot_pca("sex", pcs=(2, 3)); fig.savefig("pca.png")

        Parameters
        ----------
        color_by : str, (n,) array, or None
            ``"generation"`` (ordered groups), ``"subpopulation"`` (alias ``"subpop"``,
            ``"deme"``; groups named as the population names its demes), ``"family"``
            (``n_families`` randomly chosen families, by sibship or ``family_by="mother"`` /
            ``"father"``, in color; everyone else grey), ``"sex"``, any other attribute (``"ancestry_<deme>"``,
            ``"x"``, continuous) or a trait or component (``"y"``, ``"y.additive"``,
            continuous). An ``(n,)`` array gives one value per member (text or integers are
            groups, other numbers continuous; pass ``kind=`` to override). ``None``: plain
            points.
        pcs : (int, int) or list of pairs
            1-based components on the axes; a list of pairs makes one panel each.
        pca : PCAResult, optional
            Components of these members already computed (`Cohort.pca`); default: the leading
            ``max(pcs)`` are computed (`pca_options` go to `cohort.pca`, e.g.
            ``{"method": "exact"}``).
        family_by : {"sibship", "mother", "father"}
            Grouping of ``color_by="family"``.
        n_families : int
            Families drawn in color by ``color_by="family"`` (a reproducible random choice among
            the families with at least two members in the cohort).
        **plot_options
            `plotting.plot_pca` options: ``title``, ``label``, ``kind``, ``ax``, ``legend``,
            ``max_legend``, ``cmap``, ``s``, ``alpha``, ``figsize``, ``equal_aspect``.

        Returns
        -------
        matplotlib.figure.Figure
            Axes are labeled with each component's share of the genotype variance. Needs
            matplotlib (``pip install 'popstatgensim[plot]'``).
        """
        values, label, kind, muted = self._plot_colors(color_by, family_by, n_families)
        if pca is None:
            need = int(np.max(np.asarray(pcs)))
            pca = self.pca(k=need, **(pca_options or {}))
        elif not np.array_equal(np.asarray(pca.individuals), self.idx):
            raise ValueError("pca= was computed on other individuals than this cohort's")
        plot_options.setdefault("label", label)
        if kind is not None:
            plot_options.setdefault("kind", kind)
        if muted is not None:
            plot_options.setdefault("muted", muted)
        return pca.plot(values, pcs=pcs, **plot_options)

    def _plot_colors(self, color_by, family_by: str, n_families: int = 8):
        """``(values, label, kind or None, muted group or None)`` for `plot_pca`'s ``color_by``."""
        if color_by is None:
            return None, None, None, None
        if not isinstance(color_by, str):
            v = np.asarray(color_by)
            if v.shape != (self.n,):
                raise ValueError(f"color_by needs one value per member ({self.n})")
            return v, None, None, None
        name = color_by
        if name == "generation":
            return self.attr("generation"), "generation", "ordered", None
        if name in ("subpopulation", "subpop", "deme"):
            d = self.attr("deme")
            names = getattr(self.pop, "_deme_names", None)
            lab = [str(names[k]) if names is not None and 0 <= k < len(names) else f"deme {k}"
                   for k in d.tolist()]
            return np.array(lab), "subpopulation", "categorical", None
        if name == "family":
            f = self.family(family_by)
            ids, size = np.unique(f[f >= 0], return_counts=True)
            multi = ids[size >= 2]
            shown = set(np.random.default_rng(0).permutation(multi)[:int(n_families)].tolist())
            lab = np.array([f"{family_by} {k}" if k in shown else "other" for k in f.tolist()])
            return lab, "family", "categorical", "other"
        if name == "sex":
            return self.attr("sex"), "sex", "categorical", None
        try:
            v = np.asarray(self.attr(name))
        except MissingDataError:
            trait, _, comp = name.partition(".")
            if not self.pop.values.has(trait, comp or None):
                raise
            return self.phenotype(trait, comp or None), name, "continuous", None
        return v, name, None, None

    def ibd_kinship(self):
        """(n, n) sparse realized kinship since the founders, from the mosaics (CSR, cohort
        order); needs a mosaic store."""
        store = self.pop.genome
        if not hasattr(store, "ibd_kinship"):
            raise MissingDataError("exact IBD needs the mosaic store (storage='mosaic' on a "
                                   "linked map); this population keeps dense genotypes")
        return store.ibd_kinship(self.idx)

    def pedigree_kinship(self, base_generation: int | None = None):
        """(n, n) sparse expected (pedigree) kinship (CSR, cohort order), relative to the
        founders or to ``base_generation`` (see `Pedigree.kinship_matrix`)."""
        return self.pop.pedigree.kinship_matrix(self.idx, base_generation)

    # -- quantities and family tools (popstatgensim.quantities, cohort/impute.py) ----------------

    def quantity(self, request, *, on=None):
        """One quantity request evaluated on the members (`quantities.measure`), e.g.
        ``cohort.quantity("corr(g[i], e[j]; pairs=full_siblings)")``; returns a `Measurement`."""
        from ..quantities import measure

        return measure(self.pop, request, self, on=on)

    def relative_covariance(self, trait: str, kinds=None, *, values=("y", "g"),
                            theory=None):
        """Covariance and correlation between relatives of each class among the members, next to
        the closed-form prediction (`quantities.bundles.relative_covariance`); ``print`` the
        result for the table."""
        from ..quantities.bundles import relative_covariance

        return relative_covariance(self, trait, kinds, values=values, theory=theory)

    def mate_correlations(self, trait: str, *, values=("y", "g")):
        """Mate correlations, per matching round and pooled, of the unions that produced the
        members (`quantities.bundles.mate_correlations`)."""
        from ..quantities.bundles import mate_correlations

        return mate_correlations(self.pop, trait, individuals=self.idx, values=values)

    def segregation_variance(self, trait: str, *, value: str = "g") -> float:
        """``Var(g_o - (g_m + g_f) / 2)`` over the members with both parents
        (`quantities.bundles.segregation_variance`)."""
        from ..quantities.bundles import segregation_variance

        return segregation_variance(self.pop, trait, value=value, individuals=self.idx)

    def am_quantities(self, trait: str, **options):
        """The assortative-mating quantities of the members (`quantities.bundles.am_quantities`)."""
        from ..quantities.bundles import am_quantities

        return am_quantities(self.pop, trait, individuals=self.idx, **options)

    def impute_parental(self, method="sibs", **options):
        """Imputed sums of the members' parental genotypes, scored against the true parents
        where they have genotypes (`cohort.impute.impute_parental`)."""
        from .impute import impute_parental

        return impute_parental(self, method, **options)

    def dgrm(self, method: str = "genome_wide", **options):
        """The assortative-mating disequilibrium relationship matrix of the members
        (`cohort.grm.dgrm`)."""
        from .grm import dgrm

        return dgrm(self.genotypes, method=method, **options)

    def eo_am(self, weights, **options):
        """Even/odd-chromosome polygenic-score estimator of assortative mating on the members
        (`estimators.eo_am`)."""
        from ..estimators.eo_am import eo_am

        return eo_am(self, weights, **options)
