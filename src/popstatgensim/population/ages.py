"""Birth years over an existing pedigree: a Gaussian model of parental ages and sibling spacing.

The model (the one pedigree-inference priors assume, e.g. pedImpute's design section 2.4) has one
latent **center** ``c_u`` per union with offspring (the mean birth year of its children) and
three kinds of factor:

* a child is born at its parents' center plus spacing noise, ``b_i - c_u ~ N(0, sd_spacing^2)``;
* the center is the mother's birth year plus a maternal generation interval,
  ``c_u - b_mother ~ N(mean_mother, sd_interval^2)``;
* and the father's birth year plus a paternal one, ``c_u - b_father ~ N(mean_father,
  sd_interval^2)``;

plus a weak prior on the founders, ``b_f ~ N(0, sd_founders^2)``. For a single family this gives
the composed age-gap distributions of the literature: a child is ``mean_mother`` years younger
than its mother with variance ``sd_interval^2 + sd_spacing^2``; full siblings differ by spacing
only (variance ``2 sd_spacing^2``); half siblings through different unions differ more; the
father is on average ``mean_father - mean_mother`` years older than the mother.

**Sampling.** All birth years and centers are drawn jointly from this Gaussian by
perturb-and-solve: every factor's mean is perturbed by a draw of its noise and the weighted
least-squares problem is solved (a sparse linear system, by preconditioned conjugate gradients).
The solution is an exact draw from the joint distribution, so a pedigree with loops is handled
consistently: the gaps around a loop must add up, and the model shares that constraint among
the loop's factors rather than breaking it.

**Calibration.** In a pedigree of discrete generations with random mating (every
`Population`), loops are everywhere (a couple joins two unrelated lines, whose other couples
join others), so the shared constraints make the realized gaps tighter than the factors' own
values and pull the paternal and maternal means together (about 5.2 instead of 6.1 years, and
1.6 instead of 3 years apart, at the defaults). By default the factors' internal values are
therefore adjusted, with the same noise, until the realized gaps equal the model's: mean
maternal and paternal gaps, the pooled parent-child spread and the full-sibling spread
(`age_gap_stats` measures them). The model's parameters then describe the simulated data, as
an inference method would estimate them from parent-offspring and sibling pairs; relationships
composed of several edges (grandparents, cousins) follow from the joint model and are a little
tighter than independent edges would give.

**Biological limits.** A parent younger than ``min_parent_age`` at a child's birth, or a mother
older than ``max_mother_age``, is not allowed: the factors of each offending child (its spacing
and its parents' two intervals) get fresh noise and the system is solved again, up to
``max_redraws`` rounds (the result counts any that remain). This truncates the Gaussian
approximately, as real data are truncated. Calibration includes the redraws, so the model's values
describe the realized, truncated gaps.

**Violations on purpose.** ``noise="t"`` draws every factor's noise from a scaled Student t with
``df`` degrees of freedom (same standard deviation), so an inference method that assumes
normality can be tested on heavier tails; the means and spreads can also be set away from the
values a method assumes.

**Forward option.** The joint model above is exact for the stated factors, but in a pedigree of
discrete generations with random mating it makes a child's year regress toward its generation's
mean: the gap of a child to a parent, regressed on the parent's deviation from the generation's
mean year, has slope about -0.55 (a population whose partners are matched by age would have 0).
``method="forward"`` draws years generation by generation instead (`_forward_years`): a child's
deviation from its generation's mean is ``s * (d_mother + d_father) + e`` with ``e`` the spacing
noise, so the slope is ``s - 1`` whatever the spread. With the parents independent (random
mating) and the gap and sibling spreads held at the model's values (``s`` follows from them,
about 0.61 at the defaults), the slope is about -0.39, which is the best a fixed random-mating
pedigree allows; 0 for both parents needs partners matched by age, i.e. birth years drawn while
the pedigree is built. ``lineage_weight`` overrides ``s`` (larger is flatter, at the price of
larger partner age differences and gap spreads: it leaves the calibrated spreads, and above
``1/sqrt(2)`` the within-generation spread grows by generation). The sexes differ in mean year
within a generation by ``mean_father - mean_mother`` (fathers older), which is what makes the two
mean gaps differ with random mating. ``sd_founders`` is not used by the forward draw (founders
get the stationary spread).

**Couple term.** With age-matched mating the couple's age difference has SD
``sqrt(2 (1 - r) V)`` (``r`` the mates' correlation, ``V`` the within-generation variance), and
``Var(gap) = 2 V |slope|`` for a stationary pedigree, so the default draw ties a couple SD of
about 10 years (real cohorts: 4-6) to a gap SD of 6.1 at slope near 0. ``couple_sd`` ``u`` adds a
noise shared by each couple, ``c_u = s (d_mother + d_father) + w_u``, ``w_u ~ N(0, u^2)``,
independent of the parents' years (the children's years and, through them, the next
generation's deviations carry it). It takes ``u^2`` out of the gap variance that the lineage has
to explain: with ``sd_interval^2 = u^2 + D^2 / 4`` (``D`` the couple SD at slope 0) a couple SD
of 5 with gap SD 6.1 and sibling SD 4.95 needs ``u`` about 4.3 (`BirthYearModel.
realistic_couples`). The trade is that the same identity forces the slope away from 0 (couple
SD 5 and gap SD 6.1 give ``|slope| = 1.49 (1 - r)``) and shrinks the within-generation spread.
Siblings share the term, so the sibling spread is untouched. Opt-in (default 0).
The term is meant for age-matched mating (birth years drawn during the run): under random
mating (``assign_birth_years`` after a run) a large ``u`` cannot be combined with the gap
spread and the calibration does not converge, so keep ``u`` moderate there.

Years are continuous (decimal years); a released year of birth is ``floor`` of it, which adds
the usual rounding variance of 1/12. The whole population is shifted so that the latest
generation's mean birth year is ``latest_mean``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..core.errors import MissingDataError
from ..core.rng import Streams
from ..core.spec import Spec

__all__ = ["BirthYearModel", "BirthYears", "assign_birth_years", "age_gap_stats",
           "share_twin_years", "BIRTH_YEAR_ATTR"]

log = logging.getLogger(__name__)

#: The individual attribute that holds birth years (decimal years).
BIRTH_YEAR_ATTR = "birth_year"


def _twin_years(ind, year: np.ndarray, rows: slice | None = None) -> np.ndarray:
    """``year`` with each twin after the first given its co-twin's year (twins are born
    together), on ``rows`` (default everyone); unchanged when the population has no twins."""
    from ..mating.twins import twin_columns

    tw = twin_columns(ind)
    if tw is None:
        return year
    co = tw[0]
    ids = np.arange(co.size) if rows is None else np.arange(rows.start, rows.stop)
    second = ids[(co[ids] >= 0) & (co[ids] < ids)]
    if second.size:
        year = np.array(year, dtype=np.float64, copy=True)
        year[second] = year[co[second]]
    return year


def share_twin_years(ind, rows: slice) -> None:
    """Give each twin of ``rows`` (a generation just born) its co-twin's birth year, in the
    stored column (``BIRTH_YEAR_ATTR``)."""
    year = np.asarray(ind.attrs[BIRTH_YEAR_ATTR], dtype=np.float64)
    new = _twin_years(ind, year, rows)
    if new is not year:
        ind.add_attr(BIRTH_YEAR_ATTR, new[rows], generation=ind.n_generations - 1)


class BirthYearModel(Spec):
    """Parameters of the birth-year model (see the module notes).

    Parameters
    ----------
    mean_mother, mean_father : float
        Mean maternal and paternal age at the union's center (years). Defaults are plausible
        values for 20th-century Europe (maternal age at birth about 28, fathers about 3 years
        older); they are generating values, not literature-sourced priors.
    sd_interval : float
        Standard deviation of each parent's age at the union's center.
    sd_spacing : float
        Standard deviation of a child's birth around the union's center (full siblings then
        differ with standard deviation ``sqrt(2) * sd_spacing``).
    sd_founders : float
        Spread of the founders' birth years.
    latest_mean : float
        Mean birth year of the latest generation after the final shift.
    min_parent_age : float or None
        Smallest allowed parental age at a child's birth (None: no limit).
    max_mother_age : float or None
        Largest allowed maternal age at a child's birth (None: no limit).
    max_redraws : int
        Rounds of redrawing the factors of children that break a limit.
    noise : {"normal", "t"}
        Distribution of every factor's noise (scaled to the factor's standard deviation).
    df : float
        Degrees of freedom of ``noise="t"`` (> 2).
    method : {"joint", "forward"}
        ``"joint"`` (default): all years drawn jointly from the factor model. ``"forward"``:
        generation by generation, a child's deviation from its generation's mean is ``s`` times
        the sum of its parents' deviations plus spacing noise (see the module notes), which flattens
        the regression of a child's gap on its parent's year (slope ``s - 1``, about -0.39 at
        the calibrated ``s`` against about -0.55 for ``"joint"``).
    lineage_weight : float or None
        ``method="forward"`` only: the weight ``s`` of each parent's deviation (default None:
        solved from ``sd_interval`` and ``sd_spacing`` so the gap and sibling spreads hold).
        In [0, 1]; the gap slope is ``s - 1``.
    couple_sd : float
        ``method="forward"`` only (default 0: off, the draw is unchanged). Standard deviation
        ``u`` of a noise term shared by each couple that shifts the center of all its children's
        birth years, independent of the parents' own years (see the module notes). It is part
        of ``sd_interval`` (which keeps its meaning as the total interval spread, so the
        parent-child gap spread stays ``sqrt(sd_interval^2 + sd_spacing^2)`` while it can be
        met) and lets partners be close in age without making the gaps tight: the couple's age
        difference then has SD about ``2 sqrt(sd_interval^2 - u^2)`` at a gap slope near 0.
        Needs ``0 <= couple_sd <= sd_interval``. `BirthYearModel.realistic_couples` is a preset.
    """

    mean_mother: float = 28.0
    mean_father: float = 31.0
    sd_interval: float = 5.0
    sd_spacing: float = 3.5
    sd_founders: float = 10.0
    latest_mean: float = 1985.0
    min_parent_age: float | None = 14.0
    max_mother_age: float | None = 50.0
    max_redraws: int = 30
    noise: Literal["normal", "t"] = "normal"
    df: float = 5.0
    method: Literal["joint", "forward"] = "joint"
    lineage_weight: float | None = None
    couple_sd: float = 0.0

    @classmethod
    def realistic_couples(cls, **kwargs) -> "BirthYearModel":
        """Preset with realistic spousal age differences: ``method="forward"`` with
        ``couple_sd=4.3`` (and the other defaults), for use with age-matched mating
        (``Assortment(r, on="age")``, r about 0.9). It gives a couple age-difference SD of about
        4-5.4 years (real cohorts: 4-6; r = 0.9 gives 4.0, r = 0.8 gives 5.4) with the
        parent-child gap SD about 6.0-6.2 and the full-sibling SD 4.95 kept, against a couple SD of
        about 9.7 for the default draw. The price is a gap slope farther from 0 (-0.24 at
        r = 0.9, -0.28 at r = 0.8, against -0.04 and -0.08) and a within-generation SD of about
        9 years (against 22 and 15); see the module notes.
        ``kwargs`` override any parameter."""
        return cls(**{"method": "forward", "couple_sd": 4.3, **kwargs})

    def validate(self) -> None:
        for name in ("sd_interval", "sd_spacing", "sd_founders"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if self.max_redraws < 0:
            raise ValueError(f"max_redraws must be >= 0, got {self.max_redraws}")
        if self.noise == "t" and not self.df > 2:
            raise ValueError(f"df must be > 2 for a finite variance, got {self.df}")
        if self.lineage_weight is not None:
            if self.method != "forward":
                raise ValueError("lineage_weight needs method='forward'")
            if not 0.0 <= self.lineage_weight <= 1.0:
                raise ValueError(f"lineage_weight must be in [0, 1], got {self.lineage_weight}")
        if self.couple_sd != 0.0:
            if self.method != "forward":
                raise ValueError("couple_sd needs method='forward'")
            if not 0.0 <= self.couple_sd <= self.sd_interval:
                raise ValueError(f"couple_sd must be in [0, sd_interval], got {self.couple_sd}")
        if self.method == "forward" and self.lineage_weight is None and (
                2.0 * self.sd_interval ** 4 <= self.sd_spacing ** 4):
            raise ValueError("method='forward' needs sd_interval^4 > sd_spacing^4 / 2 to solve "
                             "the lineage weight; give lineage_weight")
        if (self.min_parent_age is not None and self.max_mother_age is not None
                and self.max_mother_age <= self.min_parent_age):
            raise ValueError("max_mother_age must exceed min_parent_age")

    # what a child's gap to each parent is, on average and in spread (single family)
    def parent_gap(self, parent: str) -> tuple[float, float]:
        """Mean and standard deviation of ``b_child - b_parent`` (``"mother"``/``"father"``)
        in a single family (no loops), before the biological limits."""
        mu = {"mother": self.mean_mother, "father": self.mean_father}[parent]
        return mu, float(np.hypot(self.sd_interval, self.sd_spacing))

    def sibling_gap_sd(self) -> float:
        """Standard deviation of the birth-year difference of two full siblings."""
        return float(np.sqrt(2.0) * self.sd_spacing)


@dataclass(frozen=True)
class BirthYears:
    """Birth years of every individual of a population (`assign_birth_years`).

    Attributes
    ----------
    year : (n,) float64
        Decimal birth year of every individual (global index order).
    center : (u,) float64
        Center of each union (NaN for unions without offspring).
    model : BirthYearModel
    redraw_rounds : int
        Rounds of redrawing needed for the biological limits.
    n_redrawn : int
        Children whose factors were redrawn at least once.
    n_violations : int
        Parent-child pairs still outside the limits after the last round.
    factors : dict
        The factor values actually used (after calibration) and the number of calibration
        solves.
    """

    year: np.ndarray
    center: np.ndarray
    model: BirthYearModel
    redraw_rounds: int
    n_redrawn: int
    n_violations: int
    factors: dict


def _noise(model: BirthYearModel, rng: np.random.Generator, size: int) -> np.ndarray:
    if model.noise == "normal":
        return rng.standard_normal(size)
    # Student t scaled to unit variance
    return rng.standard_t(model.df, size) * np.sqrt((model.df - 2.0) / model.df)


class _System:
    """The factor system of a population's pedigree (structure only; means and spreads are set
    per solve)."""

    def __init__(self, ind, uni) -> None:
        import scipy.sparse as sp

        n, n_u = ind.n, uni.n
        self.n = n
        self.gen = np.asarray(ind.generation)
        self.union = np.asarray(ind.union).astype(np.int64)
        self.child = np.flatnonzero(self.union >= 0)
        founders = np.flatnonzero(self.union < 0)
        self.used = np.unique(self.union[self.child])
        cvar = np.full(n_u, -1, dtype=np.int64)
        cvar[self.used] = n + np.arange(self.used.size)
        um = np.asarray(uni.mother)[self.used]
        uf = np.asarray(uni.father)[self.used]
        kc, ku, kf = self.child.size, self.used.size, founders.size
        self.kc, self.ku, self.kf = kc, ku, kf
        rows = np.concatenate([np.arange(kc), np.arange(kc), kc + np.arange(ku),
                               kc + np.arange(ku), kc + ku + np.arange(ku),
                               kc + ku + np.arange(ku), kc + 2 * ku + np.arange(kf)])
        cols = np.concatenate([self.child, cvar[self.union[self.child]], cvar[self.used], um,
                               cvar[self.used], uf, founders])
        vals = np.concatenate([np.ones(kc), -np.ones(kc), np.ones(ku), -np.ones(ku),
                               np.ones(ku), -np.ones(ku), np.ones(kf)])
        self.n_fac, self.n_var = kc + 2 * ku + kf, n + ku
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(self.n_fac, self.n_var))
        self._At = self.A.T.tocsr()
        self._solve_cache = None
        self.u_row = np.full(n_u, -1, dtype=np.int64)
        self.u_row[self.used] = np.arange(ku)
        self.mother = np.asarray(ind.mother)[self.child]
        self.father = np.asarray(ind.father)[self.child]

    def factors(self, mean_mother, mean_father, sd_interval, sd_spacing, sd_founders):
        kc, ku, kf = self.kc, self.ku, self.kf
        mean = np.concatenate([np.zeros(kc), np.full(ku, mean_mother), np.full(ku, mean_father),
                               np.zeros(kf)])
        sd = np.concatenate([np.full(kc, sd_spacing), np.full(2 * ku, sd_interval),
                             np.full(kf, sd_founders)])
        sd.setflags(write=False)
        return mean, sd

    def _normal_system(self, sd: np.ndarray):
        """Cached ``(AtW, N, dinv)`` keyed on ``sd`` (reused across biological-limit redraws)."""
        cached = self._solve_cache
        if cached is not None:
            c_sd, c_copy, AtW, N, dinv = cached
            if c_sd is sd and (not sd.flags.writeable or np.array_equal(sd, c_copy)):
                return AtW, N, dinv
        w = 1.0 / sd ** 2
        AtW = self._At.multiply(w).tocsr()
        N = (AtW @ self.A).tocsr()
        dinv = np.ascontiguousarray(1.0 / N.diagonal(), dtype=np.float64)
        c_copy = sd.copy() if sd.flags.writeable else None
        self._solve_cache = (sd, c_copy, AtW, N, dinv)
        return AtW, N, dinv

    def solve(self, target, sd, x0=None) -> np.ndarray:
        """Weighted least squares ``argmin sum(((A x - target) / sd)^2)`` by preconditioned
        conjugate gradients on the normal equations (to 1e-10 relative residual)."""
        from . import _ages_kernels as _ak

        AtW, N, dinv = self._normal_system(sd)
        rhs = np.ascontiguousarray(AtW @ target, dtype=np.float64)
        x = np.zeros(self.n_var, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
        info = _ak.pcg_csr(N.indptr, N.indices, N.data, dinv, rhs, x, 1e-10, 20 * self.n_var)
        if info != 0:
            raise RuntimeError(f"birth years: the linear solve did not converge ({info})")
        return x

    def violations(self, model: BirthYearModel, year: np.ndarray) -> np.ndarray:
        """Positions (into ``child``) of children born outside the limits."""
        c = self.child
        gm, gf = year[c] - year[self.mother], year[c] - year[self.father]
        bad = np.zeros(c.size, dtype=bool)
        if model.min_parent_age is not None:
            bad |= (gm < model.min_parent_age) | (gf < model.min_parent_age)
        if model.max_mother_age is not None:
            bad |= gm > model.max_mother_age
        return np.flatnonzero(bad)


def _age_gap_stats_tables(ind, year: np.ndarray) -> dict:
    """Realized age gaps computed directly from an individuals table (or generation slice)."""
    year = np.asarray(year, dtype=np.float64)
    union = np.asarray(ind.union)
    mo = np.asarray(ind.mother)
    fa = np.asarray(ind.father)
    has_parents = (union >= 0) & (mo >= 0) & (fa >= 0) & np.isfinite(year)
    c = np.flatnonzero(has_parents)
    if c.size:
        ok = np.isfinite(year[mo[c]]) & np.isfinite(year[fa[c]])
        c = c[ok]
    if c.size == 0:
        return {"mother_mean": float("nan"), "mother_sd": float("nan"),
                "father_mean": float("nan"), "father_sd": float("nan"),
                "parent_sd": float("nan"), "sibling_sd": float("nan"),
                "n_parent_child": 0, "n_sibships": 0}
    gm = year[c] - year[mo[c]]
    gf = year[c] - year[fa[c]]
    u = union[c]
    _, inv, cnt = np.unique(u, return_inverse=True, return_counts=True)
    mu = np.bincount(inv, weights=year[c]) / cnt
    ss = float(((year[c] - mu[inv]) ** 2).sum())
    dof = int(c.size - cnt.size)
    sib = float(np.sqrt(2.0 * ss / dof)) if dof > 0 else float("nan")
    return {"mother_mean": float(gm.mean()), "mother_sd": float(gm.std()),
            "father_mean": float(gf.mean()), "father_sd": float(gf.std()),
            "parent_sd": float(np.sqrt(0.5 * (gm.var() + gf.var()))), "sibling_sd": sib,
            "n_parent_child": int(c.size), "n_sibships": int((cnt >= 2).sum())}


def age_gap_stats(pop, year=None) -> dict:
    """Realized age gaps of a population's pedigree.

    Returns a dict: ``mother_mean``, ``mother_sd``, ``father_mean``, ``father_sd`` (birth year
    of the child minus the parent's, over every parent-child pair with finite birth years),
    ``parent_sd`` (both sexes pooled around their own means), ``sibling_sd`` (standard deviation
    of the difference of two full siblings, from the within-union variance), ``n_parent_child``
    and ``n_sibships``.

    ``year`` defaults to the population's ``"birth_year"`` attribute.
    """
    ind = pop.individuals
    if year is None:
        if BIRTH_YEAR_ATTR not in ind.attrs:
            raise MissingDataError("no birth years: call assign_birth_years(pop) first")
        year = np.asarray(ind.attrs[BIRTH_YEAR_ATTR])
    return _age_gap_stats_tables(ind, year)


def _lineage(model: BirthYearModel, sd_interval: float, sd_spacing: float,
             mate_correlation: float = 0.0):
    """Weight ``s`` of each parent's deviation and the stationary spread ``V`` (variance) of the
    deviations, for the forward draw.

    With the mates' deviations correlated ``r`` (``k = 1 + r``; 0 for random mating), a child's
    deviation ``s (d_m + d_f) + e`` has variance ``2 s^2 k V + e^2``, which is ``V`` at
    stationarity, and its gap to a parent has variance ``2 V (1 - s k)``, which must equal
    ``sd_interval^2 + sd_spacing^2`` (``e = sd_spacing``). The gap slope on the parent's
    deviation is ``s k - 1``. ``V`` is finite while ``2 s^2 k < 1``; otherwise (only with a
    given ``lineage_weight`` or ``r = 1``) ``sd_founders^2`` is returned."""
    ve, i2 = sd_spacing ** 2, sd_interval ** 2
    k = 1.0 + float(mate_correlation)
    u2 = float(model.couple_sd) ** 2
    if model.lineage_weight is not None:
        s = float(model.lineage_weight)
    elif u2 > 0.0:
        # couple term: the child's deviation carries the shared noise, so its noise variance is
        # N = ve + u^2 while the gap variance G = i2 + ve is unchanged: G (1 - 2 s^2 k) =
        # 2 N (1 - s k); at the edge of feasibility (no root) s is the vertex N / (2 G)
        n2, g2 = ve + u2, i2 + ve
        s = (n2 * k + np.sqrt(max(n2 * n2 * k * k - 2.0 * g2 * k * (2.0 * n2 - g2), 0.0))) / (
            2.0 * g2 * k)
        s = min(s, 1.0)
    elif mate_correlation == 0.0:
        s = (ve + np.sqrt(max(2.0 * i2 * i2 - ve * ve, 0.0))) / (2.0 * (i2 + ve))
    else:
        s = (ve * k + np.sqrt(max(ve * ve * k * k + 2.0 * k * (i2 * i2 - ve * ve), 0.0))) / (
            2.0 * (i2 + ve) * k)
    V = (ve + u2) / (1.0 - 2.0 * s * s * k) if 2.0 * s * s * k < 1.0 - 1e-9 else model.sd_founders ** 2
    return float(s), float(V)


def _forward_years(ind, uni, model, f, z_f, z_e, streams, redraw_cache, z_w=None):
    """Forward draw with factor values ``f = (mean_mother, mean_father, sd_interval,
    sd_spacing)`` and fixed noise ``z_f`` (founders) and ``z_e`` (spacing, per individual).
    Returns ``(year, center_by_union, rounds, redrawn (n,) bool, n_bad)``."""
    mm, mf, sd_i, sd_s = f
    s, V = _lineage(model, sd_i, sd_s)
    n = ind.n
    gen = np.asarray(ind.generation)
    sex = np.asarray(ind.sex)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    un = np.asarray(ind.union).astype(np.int64)
    delta = mf - mm
    shift = mm + 0.5 * delta                     # generation to generation
    off = np.where(sex == 0, 0.5 * delta, -0.5 * delta)
    d = np.zeros(n)
    base = np.zeros(n)                           # generation mean
    cen = np.zeros(n)                            # child's center (deviation part)
    redrawn = np.zeros(n, dtype=bool)
    rounds = 0
    nbad = 0
    for g in np.unique(gen):
        sel = np.flatnonzero(gen == g)
        fnd = sel[un[sel] < 0]
        d[fnd] = np.sqrt(V) * z_f[fnd]
        base[sel] = (g - gen.min()) * shift
        ch = sel[un[sel] >= 0]
        if not ch.size:
            continue
        m, p = mo[ch], fa[ch]
        lin = s * (d[m] + d[p])
        if z_w is not None:
            lin = lin + model.couple_sd * z_w[un[ch]]
        e = sd_s * z_e[ch]
        yr = base[ch] + off[ch] + lin + e
        def bad_of(yr_):
            gm, gf = yr_ - (base[m] + off[m] + d[m]), yr_ - (base[p] + off[p] + d[p])
            b = np.zeros(ch.size, dtype=bool)
            if model.min_parent_age is not None:
                b |= (gm < model.min_parent_age) | (gf < model.min_parent_age)
            if model.max_mother_age is not None:
                b |= gm > model.max_mother_age
            return b
        bad = bad_of(yr)
        r = 0
        while bad.any() and r < model.max_redraws:
            r += 1
            redrawn[ch[bad]] = True
            key = (int(g), r)
            if key not in redraw_cache:
                redraw_cache[key] = _noise(model, streams.get("birth_years", 1000 * (int(g) + 1) + r), ch.size)
            e[bad] = sd_s * redraw_cache[key][bad]
            yr = base[ch] + off[ch] + lin + e
            bad = bad_of(yr)
        rounds = max(rounds, r)
        nbad += int(bad.sum())
        d[ch] = lin + e
        cen[ch] = base[ch] + lin
    year = base + off + d
    return year, cen, rounds, redrawn, nbad


# -- birth years drawn during the run (Population(birth_years=...)) -----------------------------

#: Stream of the birth years drawn during a run: ``(_RUN_STREAM, g, round)``.
_RUN_STREAM = "birth_years:run"


def _run_model(model) -> BirthYearModel:
    """The model of ``Population(birth_years=...)``: a `BirthYearModel` (or dict for one) with
    ``method="forward"``."""
    model = model if isinstance(model, BirthYearModel) else BirthYearModel.from_dict(model)
    if model.method != "forward":
        raise ValueError("birth years drawn during the run need BirthYearModel(method='forward') "
                         "(the joint draw needs the whole pedigree; use assign_birth_years after "
                         "the run for it)")
    if model.sd_spacing <= 0.5 * abs(model.mean_father - model.mean_mother):
        raise ValueError("birth years drawn during the run need sd_spacing > |mean_father - "
                         "mean_mother| / 2 (brothers and sisters differ by that offset)")
    return model


def _run_spacing(model: BirthYearModel) -> float:
    """Standard deviation of the spacing noise of the draw during the run: the sexes' offsets
    (+-half the paternal-maternal difference) add ``half^2`` to the variance of a child around
    its union's center, so the noise has ``sd_spacing^2 - half^2`` and the full-sibling spread
    is the model's."""
    half = 0.5 * (model.mean_father - model.mean_mother)
    return float(np.sqrt(model.sd_spacing ** 2 - half ** 2))


def _sex_deviations(year, sex, rows):
    """Deviation of each individual of ``rows`` from its sex's mean year in ``rows``, and the
    two means (female, male)."""
    y, sx = year[rows], sex[rows]
    mu = [float(y[sx == k].mean()) if (sx == k).any() else float(y.mean()) for k in (0, 1)]
    return y - np.where(sx == 0, mu[0], mu[1]), mu


def _run_founders(ind, model: BirthYearModel, streams: Streams) -> None:
    """Birth years of the founders (generation 0), stored as `BIRTH_YEAR_ATTR`.

    The deviations have the stationary spread of random mating for now; the first generation's
    draw rescales them to the spread that the mates' realized correlation implies (only ranks
    matter for mating, so the rescaling changes no pairing)."""
    rows = ind.generation_slice(0)
    sex = np.asarray(ind.sex[rows])
    _, V = _lineage(model, model.sd_interval, _run_spacing(model))
    half = 0.5 * (model.mean_father - model.mean_mother)
    z = _noise(model, streams.get(_RUN_STREAM, 0, 0), sex.size)
    year = model.latest_mean + np.where(sex == 0, half, -half) + np.sqrt(V) * z
    year = year - year.mean() + model.latest_mean
    ind.add_attr(BIRTH_YEAR_ATTR, year, generation=0)


def _run_generation(ind, model: BirthYearModel, g: int, streams: Streams) -> dict:
    """Birth years of generation ``g`` (just born) from its parents' (`method="forward"`).

    A child of sex ``x`` is born at ``mid + shift + off_x + s (d_m + d_f) + e``: ``mid`` the
    mean of the parents' generation's female and male mean years, ``shift`` the mean
    generation interval ``(mean_mother + mean_father) / 2``, ``off_x`` half the paternal-maternal
    difference (+ for daughters, - for sons, so fathers are older), ``d_m``, ``d_f`` the parents'
    deviations from their sex's mean year in their generation, and ``e`` spacing noise
    (`_run_spacing`). ``s`` is solved (`_lineage`) from the model's spreads and the realized
    correlation ``r`` of the mates' deviations over the children, so the gap and sibling spreads
    hold at the stationary spread; the gap slope on the parent's deviation is ``s (1 + r) - 1``,
    near 0 when mates are matched closely by age. Daughters and sons are then shifted (each by
    a constant, of the order of the sampling error of their means) so the generation's mean
    maternal and paternal gaps average ``(mean_mother + mean_father) / 2`` and its daughters'
    mean year exceeds its sons' by ``mean_father - mean_mother`` exactly; without this the
    sampling error of the sexes' means, large when the within-generation spread is (as under
    close age matching), would carry into the next generation's mean gaps. Children outside the
    biological limits get fresh spacing noise (``max_redraws`` rounds). The whole column is
    then shifted so the latest generation's mean year is ``latest_mean``. Returns the
    generation's diagnostics."""
    year = np.asarray(ind.attrs[BIRTH_YEAR_ATTR], dtype=np.float64).copy()
    sex = np.asarray(ind.sex)
    rows = ind.generation_slice(g)
    ch = np.arange(rows.start, rows.stop)
    m, p = np.asarray(ind.mother)[ch], np.asarray(ind.father)[ch]
    prow = ind.generation_slice(g - 1)
    if ch.size and (m.min() < prow.start or p.min() < prow.start or max(m.max(), p.max()) >= prow.stop):
        raise ValueError("birth years drawn during the run need every parent in the previous "
                         "generation")
    d = np.zeros_like(year)
    d[prow], mu = _sex_deviations(year, sex, prow)
    r = 0.0
    if ch.size > 2 and d[m].std() > 0 and d[p].std() > 0:
        r = float(np.corrcoef(d[m], d[p])[0, 1])
    r_used = float(np.clip(r, -0.99, 0.99))
    sd_e = _run_spacing(model)
    s, V = _lineage(model, model.sd_interval, sd_e, r_used)
    if g == 1:              # founders: rescale to the stationary spread of the realized r
        sd0 = float(d[prow].std())
        if sd0 > 0:
            d[prow] *= np.sqrt(V) / sd0
            year[prow] = np.where(sex[prow] == 0, mu[0], mu[1]) + d[prow]
    half = 0.5 * (model.mean_father - model.mean_mother)
    base = 0.5 * (mu[0] + mu[1]) + 0.5 * (model.mean_mother + model.mean_father)
    off = np.where(sex[ch] == 0, half, -half)
    fem = sex[ch] == 0
    both = fem.any() and (~fem).any()
    mid_gap = 0.5 * (model.mean_mother + model.mean_father)
    z0 = _noise(model, streams.get(_RUN_STREAM, g, 0), ch.size)
    union = np.asarray(ind.union)[ch]
    _, uinv, ucnt = np.unique(union, return_inverse=True, return_counts=True)
    w = np.zeros(ch.size)       # couple term: shared by the children of a union
    if model.couple_sd > 0:
        w = model.couple_sd * _noise(model, streams.get(_RUN_STREAM, g, 1000), ucnt.size)[uinv]
    sib_dof = int(ch.size - ucnt.size)
    t_sib = model.sibling_gap_sd()

    # loop invariants of the calibration below (a few solves, each of up to max_redraws + 1
    # rounds): the parents' years and their mean, the sexes' positions, the children's center
    # without the noise, and each round's fresh noise (the same in every solve, so drawn once
    # and kept: at most max_redraws arrays of the generation's size)
    ym, yp = year[m], year[p]
    pmid = 0.5 * (ym + yp)
    fi, mi = np.flatnonzero(fem), np.flatnonzero(~fem)
    dsum = d[m] + d[p]
    bo = base + off
    fresh = {}

    # one redraw round is three compiled passes (`_ages_kernels`); the means between them are
    # numpy's over the gathered daughters' and sons' years, so the years are the same bits as
    # the vectorized round (pin the sexes' mean difference and the mean gap, then the limits)
    from . import _ages_kernels as AK

    n_ch = ch.size
    sign = np.where(fem, 1.0, -1.0)
    min_age = -np.inf if model.min_parent_age is None else float(model.min_parent_age)
    max_mother = np.inf if model.max_mother_age is None else float(model.max_mother_age)
    buf_f, buf_m = np.empty(fi.size), np.empty(mi.size)
    gap = np.empty(n_ch)
    no_fresh = np.empty(0)

    def one_round(bol, e, fr, bad, sd_n, yr, redrawn):
        """Years of one round into ``yr`` (fresh noise ``fr`` where ``bad``); updates ``bad``
        and ``redrawn`` and returns whether any child is outside the limits."""
        AK.round_years(bol, e, fr, bad, sd_n, fi, mi, yr, buf_f, buf_m)
        if both:
            hg = 0.5 * (buf_f.mean() - buf_m.mean() - 2.0 * half)
            AK.shift_sexes(yr, sign, hg, pmid, gap)
        else:
            np.subtract(yr, pmid, out=gap)
        c = mid_gap - float(np.mean(gap)) if n_ch else 0.0
        return AK.shift_and_limits(yr, c, ym, yp, min_age, max_mother, bad, redrawn)

    def draw(sd_i, sd_n):
        """The generation's years with interval and noise spreads ``sd_i``, ``sd_n`` (the same
        noise in every call)."""
        s_, V_ = _lineage(model, sd_i, sd_n, r_used)
        bol = bo + (s_ * dsum + w)
        e = sd_n * z0
        yr = np.empty(n_ch)
        bad = np.zeros(n_ch, dtype=bool)
        redrawn = np.zeros(n_ch, dtype=bool)
        any_bad = one_round(bol, e, no_fresh, bad, sd_n, yr, redrawn)
        rounds = 0
        while any_bad and rounds < model.max_redraws:
            rounds += 1
            if rounds not in fresh:
                fresh[rounds] = _noise(model, streams.get(_RUN_STREAM, g, rounds), n_ch)
            any_bad = one_round(bol, e, fresh[rounds], bad, sd_n, yr, redrawn)
        return yr, bad, redrawn, rounds, s_, V_

    def realized(yr):
        """Full-sibling spread of the generation (as `age_gap_stats`)."""
        um = np.bincount(uinv, weights=yr) / ucnt
        return float(np.sqrt(2.0 * ((yr - um[uinv]) ** 2).sum() / sib_dof))

    # calibration of the sibling spread: adjust the noise spread, with the same noise, until
    # this generation's full-sibling spread is the model's (the pinning above and the limits'
    # redraws move it a little). The parent-child spread is not calibrated per generation: it
    # can only move through the lineage weight, which would also move the next generation's
    # spread and make it oscillate; it comes from the stationary solve (`_lineage`).
    sd_i, sd_n = model.sd_interval, sd_e
    yr, bad, redrawn, rounds, s, V = draw(sd_i, sd_n)
    solves = 1
    if sib_dof > 0:
        for solves in range(2, 22):
            sib = realized(yr)
            if not sib > 0 or abs(sib / t_sib - 1.0) < 2e-3:
                solves -= 1
                break
            sd_n *= t_sib / sib
            yr, bad, redrawn, rounds, s, V = draw(sd_i, sd_n)
    if bad.any():
        log.warning("birth years: %d children of generation %d remain outside the age limits "
                    "after %d redraw rounds", int(bad.sum()), g, rounds)
    year[ch] = yr
    if ch.size:
        year += model.latest_mean - float(yr.mean())
    ind.add_attr(BIRTH_YEAR_ATTR, year)
    dev, _ = _sex_deviations(year, sex, rows)
    return {"mate_correlation": r, "lineage_weight": s,
            "gap_slope_expected": s * (1.0 + r_used) - 1.0,
            "sd_stationary": float(np.sqrt(V)), "sd_parents": float(d[prow].std()),
            "sd_children": float(dev.std()) if dev.size else float("nan"),
            "sd_interval_used": float(sd_i), "sd_noise_used": float(sd_n),
            "calibration_solves": int(solves),
            "redraw_rounds": rounds, "n_redrawn": int(redrawn.sum()), "n_violations": int(bad.sum())}


@dataclass(frozen=True)
class _SubIndividuals:
    """Lightweight view of a generation subset of `Individuals`, re-indexed to ``0..n-1``."""

    n: int
    generation: np.ndarray
    sex: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    union: np.ndarray


@dataclass(frozen=True)
class _SubUnions:
    """Lightweight view of unions whose parents and children lie inside `_SubIndividuals`."""

    n: int
    mother: np.ndarray
    father: np.ndarray


def _resolve_generations(n_generations: int, generations) -> list[int]:
    """Normalize ``generations`` (int, slice, or sequence of ints) into sorted generation ids."""
    if isinstance(generations, slice):
        gens = list(range(n_generations))[generations]
    elif isinstance(generations, (int, np.integer)):
        k = int(generations)
        if k == 0:
            raise ValueError("generations must be non-zero")
        count = k if k > 0 else -k
        gens = list(range(max(0, n_generations - count), n_generations))
    else:
        gens = []
        for g in generations:
            gi = int(g)
            if gi < 0:
                gi += n_generations
            if not 0 <= gi < n_generations:
                raise IndexError(f"generation {g} out of range for {n_generations} generations")
            gens.append(gi)
        gens = sorted(set(gens))
    if not gens:
        raise ValueError("generations selected no generations")
    return gens


def _slice_pedigree(ind, uni, gens: list[int]):
    """Build ``(_SubIndividuals, _SubUnions, keep_ind, keep_union)`` for generations ``gens``.

    Individuals whose mother or father lies outside ``gens`` become founders (``mother=-1``,
    ``father=-1``, ``union=-1``) of the sub-pedigree so the solver runs only on ``keep_ind``.
    """
    slices = [ind.generation_slice(g) for g in gens]
    parts = [np.arange(sl.start, sl.stop, dtype=np.int64) for sl in slices]
    keep_ind = np.concatenate(parts)
    n_sub = int(keep_ind.size)

    # Fast O(1) mapping when keep_ind is a single contiguous range [lo, hi)
    contiguous = (len(slices) == 1
                  or all(slices[k].stop == slices[k + 1].start for k in range(len(slices) - 1)))
    gen_sub = np.asarray(ind.generation)[keep_ind]
    sex_sub = np.asarray(ind.sex)[keep_ind]
    mo_raw = np.asarray(ind.mother, dtype=np.int64)[keep_ind]
    fa_raw = np.asarray(ind.father, dtype=np.int64)[keep_ind]
    un_raw = np.asarray(ind.union, dtype=np.int64)[keep_ind]

    if contiguous:
        lo, hi = int(slices[0].start), int(slices[-1].stop)
        in_sub = (un_raw >= 0) & (mo_raw >= lo) & (mo_raw < hi) & (fa_raw >= lo) & (fa_raw < hi)
        mo_sub = np.where(in_sub, mo_raw - lo, -1).astype(np.int64)
        fa_sub = np.where(in_sub, fa_raw - lo, -1).astype(np.int64)
    else:
        g2l = np.full(ind.n, -1, dtype=np.int64)
        g2l[keep_ind] = np.arange(n_sub, dtype=np.int64)
        mo_l = np.where(mo_raw >= 0, g2l[np.maximum(mo_raw, 0)], -1)
        fa_l = np.where(fa_raw >= 0, g2l[np.maximum(fa_raw, 0)], -1)
        in_sub = (un_raw >= 0) & (mo_l >= 0) & (fa_l >= 0)
        mo_sub = np.where(in_sub, mo_l, -1).astype(np.int64)
        fa_sub = np.where(in_sub, fa_l, -1).astype(np.int64)

    keep_union = np.unique(un_raw[in_sub]) if in_sub.any() else np.zeros(0, dtype=np.int64)
    un_sub = np.full(n_sub, -1, dtype=np.int64)
    if keep_union.size:
        un_sub[in_sub] = np.searchsorted(keep_union, un_raw[in_sub])
        u_mo_raw = np.asarray(uni.mother, dtype=np.int64)[keep_union]
        u_fa_raw = np.asarray(uni.father, dtype=np.int64)[keep_union]
        if contiguous:
            u_mo = u_mo_raw - lo
            u_fa = u_fa_raw - lo
        else:
            u_mo = g2l[u_mo_raw]
            u_fa = g2l[u_fa_raw]
    else:
        u_mo = np.zeros(0, dtype=np.int64)
        u_fa = np.zeros(0, dtype=np.int64)

    return (_SubIndividuals(n_sub, gen_sub, sex_sub, mo_sub, fa_sub, un_sub),
            _SubUnions(int(keep_union.size), u_mo, u_fa), keep_ind, keep_union)


def assign_birth_years(pop, model: BirthYearModel | dict | None = None, *,
                       seed: int | None = None, store: bool = True,
                       calibrate: bool = True, generations=None) -> BirthYears:
    """Draw birth years for individuals of ``pop`` from ``model`` (see the module notes).

    Parameters
    ----------
    pop : Population
        Any object with ``individuals`` (an `Individuals` table), ``unions`` and ``streams``.
    model : BirthYearModel or dict, optional
        Default `BirthYearModel()`.
    seed : int, optional
        Seed of the draw; default the population's stream ``"birth_years"``.
    store : bool
        Store the years as the individual attribute ``"birth_year"`` (`BIRTH_YEAR_ATTR`), so
        ``cohort.attr("birth_year")``, sampling designs and the exporter use them. Individuals
        added by later generations (or excluded by ``generations``) get NaN until this is
        called again.
    calibrate : bool
        In a pedigree of discrete generations with random mating, the couple factors share
        their constraints across loops, so the realized gaps are tighter than the factors' own
        values (and the paternal and maternal means are pulled together). With ``calibrate``
        the factors' internal values are adjusted (a few solves with the same noise) until the
        realized mean maternal and paternal gaps, the pooled parent-child spread and the
        full-sibling spread equal the model's (`BirthYearModel.parent_gap`,
        `BirthYearModel.sibling_gap_sd`); without it the model's values are used as factor
        values directly. ``BirthYears.factors`` records the values used.
    generations : int, slice, or sequence of int, optional
        Restrict the solve to a subset of generations (e.g. ``generations=8`` or
        ``generations=slice(-8, None)`` for the last 8 census-tail generations). Excluded
        generations receive ``NaN`` in ``BirthYears.year`` (and in the stored attribute), and
        the earliest included generation is treated as the sub-pedigree's founders. None
        (default) solves the full pedigree.

    Returns
    -------
    BirthYears
    """
    model = BirthYearModel() if model is None else (
        model if isinstance(model, BirthYearModel) else BirthYearModel.from_dict(model))
    streams = Streams(seed) if seed is not None else pop.streams
    full_ind = pop.individuals
    full_uni = pop.unions
    if full_ind.n == 0:
        raise MissingDataError("the population has no individuals")

    keep_ind: np.ndarray | None = None
    keep_union: np.ndarray | None = None
    if generations is not None:
        gens = _resolve_generations(full_ind.n_generations, generations)
        if gens != list(range(full_ind.n_generations)):
            ind, uni, keep_ind, keep_union = _slice_pedigree(full_ind, full_uni, gens)
        else:
            ind, uni = full_ind, full_uni
    else:
        ind, uni = full_ind, full_uni

    forward = model.method == "forward"
    fixed_s = forward and model.lineage_weight is not None   # the parent spread is then not calibrated
    fac = [model.mean_mother, model.mean_father, model.sd_interval, model.sd_spacing]
    t_mid = 0.5 * (model.mean_mother + model.mean_father)
    t_delta = model.mean_father - model.mean_mother
    t_par = model.parent_gap("mother")[1]
    t_sib = model.sibling_gap_sd()
    iterations = 0
    if forward:
        S = None
        z_f = _noise(model, streams.get("birth_years", 0), ind.n)
        z_e = _noise(model, streams.get("birth_years", 1), ind.n)
        z_w = (_noise(model, streams.get("birth_years", 2), uni.n)
               if model.couple_sd > 0 else None)
        cache: dict = {}
        has_child = bool((np.asarray(ind.union) >= 0).any())

        def realize(f, x0):
            year, cen, rounds, redrawn, nbad = _forward_years(ind, uni, model, f, z_f, z_e,
                                                              streams, cache, z_w)
            return year, rounds, redrawn, np.zeros(nbad, dtype=np.int64), cen
        x, rounds, redrawn, bad, cen = realize(fac, None)
        n_ind, kc = ind.n, int(has_child)
        gen_arr = np.asarray(ind.generation)
    else:
        S = _System(ind, uni)
        n_ind, kc = S.n, S.kc
        gen_arr = S.gen
        z = _noise(model, streams.get("birth_years", 0), S.n_fac)

        def realize(f, x0):
            """Solve with factor values ``f`` and the fixed noise, then redraw the factors of
            children outside the limits (fresh noise per round, the same in every call)."""
            mean, sd = S.factors(*f, model.sd_founders)
            eps = sd * z
            x = S.solve(mean + eps, sd, x0)
            redrawn = np.zeros(S.kc, dtype=bool)
            rounds = 0
            bad = S.violations(model, x[:S.n])
            while bad.size and rounds < model.max_redraws:
                rounds += 1
                redrawn[bad] = True
                ur = S.u_row[S.union[S.child[bad]]]
                rows = np.unique(np.concatenate([bad, S.kc + ur, S.kc + S.ku + ur]))
                eps[rows] = sd[rows] * _noise(model, streams.get("birth_years", rounds), rows.size)
                x = S.solve(mean + eps, sd, x)
                bad = S.violations(model, x[:S.n])
            return x, rounds, redrawn, bad, None
        x, rounds, redrawn, bad, cen = realize(fac, None)
    if calibrate and kc:
        for iterations in range(1, 21):
            st = _age_gap_stats_tables(ind, x[:n_ind])
            r_mid = 0.5 * (st["mother_mean"] + st["father_mean"])
            r_delta = st["father_mean"] - st["mother_mean"]
            if (abs(r_mid - t_mid) < 0.02 and abs(r_delta - t_delta) < 0.02
                    and (fixed_s or abs(st["parent_sd"] / t_par - 1.0) < 2e-3)
                    and abs(st["sibling_sd"] / t_sib - 1.0) < 2e-3):
                break
            mid = 0.5 * (fac[0] + fac[1]) + (t_mid - r_mid)
            delta = (fac[1] - fac[0]) + (t_delta - r_delta)
            fac = [mid - 0.5 * delta, mid + 0.5 * delta, fac[2] if fixed_s else fac[2] * t_par / st["parent_sd"],
                   fac[3] * t_sib / st["sibling_sd"]]
            x, rounds, redrawn, bad, cen = realize(fac, x)
    if bad.size:
        log.warning("birth years: %d parent-child pairs remain outside the age limits after %d "
                    "redraw rounds", bad.size, rounds)
    year_sub = x[:n_ind]
    latest = gen_arr == gen_arr.max()
    shift = model.latest_mean - float(year_sub[latest].mean())
    year_sub = year_sub + shift
    center_sub = np.full(uni.n, np.nan)
    if forward:
        un = np.asarray(ind.union).astype(np.int64)
        ch = np.flatnonzero(un >= 0)
        center_sub[un[ch]] = cen[ch] + shift
    else:
        center_sub[S.used] = x[S.n:] + shift

    if keep_ind is None:
        year = year_sub
        center = center_sub
    else:
        year = np.full(full_ind.n, np.nan, dtype=np.float64)
        year[keep_ind] = year_sub
        center = np.full(full_uni.n, np.nan, dtype=np.float64)
        if keep_union is not None and keep_union.size:
            center[keep_union] = center_sub

    year = _twin_years(full_ind, year)
    if store:
        full_ind.add_attr(BIRTH_YEAR_ATTR, year)
    return BirthYears(year=year, center=center, model=model, redraw_rounds=rounds,
                      n_redrawn=int(redrawn.sum()), n_violations=int(bad.size),
                      factors={"mean_mother": float(fac[0]), "mean_father": float(fac[1]),
                               "sd_interval": float(fac[2]), "sd_spacing": float(fac[3]),
                               "calibration_solves": int(iterations)})
