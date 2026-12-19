"""The yearly mating model (mating_model.tex, Section 2): separation, matching, reproduction.

A generation lives through the years in which any of its members is fertile. Each year:

1. **separation** -- each mate pair separates with probability ``separation[pair age]``; a pair
   also ends when either mate leaves the fertile window (not counted as a separation);
2. **matching** -- the unmated fertile individuals are matched by the pair-weight law
   (eq:matching-law, eq:pair-weight; `matching.sample_matching`), with mating propensities by
   age and mating history, the affinity on the matching variables, and the relatedness penalty;
3. **reproduction** -- each mate pair has an offspring with probability (eq:birth-prob)
   ``nu * phi_i * phi_j * f_age(mother's age) * f_pair(pair age) * f_parity(earlier offspring of
   both) * f_spacing(tau)``, ``tau`` the whole calendar years since the mother's last birth
   (``f_spacing(1) = fertility_year_after_birth``, ``f_spacing(tau) = exp(-fertility_decay_after_birth
   (tau - 2))`` for ``tau >= 2``; one before her first birth).

Nothing in steps 1 and 2 depends on reproduction (propensities read age and mating history
only), so a generation runs in two phases: all years of separation and matching first (the
mate-pair spells), then reproduction over the pair-years. Under soft size regulation
(``size="target"``) the fertility level ``nu`` is then solved on the second phase alone so that
the expected number of births, given the generation's mating history, equals the target
(Assumption Soft-size-regulation); the births are drawn with fresh randomness, so the realized
size varies around the target and deviations do not accumulate over generations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Mapping

import numpy as np

from ...core.spec import Spec
from ..twins import Twins
from . import _kernels as K
from .affinity import Affinity
from .matching import Candidates, sample_matching
from .relatedness import AncestorTable, ancestor_table

__all__ = ["YearlyMating", "YearlyOutcome", "eta_from_rate", "rate_from_eta"]


def eta_from_rate(m):
    """Mating propensity giving a yearly mating probability ``m`` when every pair weight is
    equal (eq:weight-from-rate): ``e^{2 eta} = m / (1 - m)^2``."""
    m = np.clip(np.asarray(m, dtype=float), 1e-9, 1 - 1e-9)
    out = 0.5 * np.log(m / (1 - m) ** 2)
    return float(out) if out.ndim == 0 else out


def rate_from_eta(eta):
    """Inverse of `eta_from_rate`: the yearly mating probability of propensity ``eta``."""
    c = np.exp(2 * np.asarray(eta, dtype=float))
    out = 1 - 2 / (1 + np.sqrt(1 + 4 * c))      # u = 1/(1 + c u)  ->  m = 1 - u
    return float(out) if out.ndim == 0 else out


def _table(values, n: int) -> np.ndarray:
    """A table of ``n`` entries from a tuple whose last value continues."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("a table needs at least one value")
    if v.size >= n:
        return v[:n].copy()
    return np.concatenate([v, np.full(n - v.size, v[-1])])


@dataclass
class YearlyOutcome:
    """One generation of the yearly mechanism, on local positions ``0..n-1``.

    Mate-pair spells (``u`` rows, in order of formation): ``pair_female``, ``pair_male``,
    ``pair_formed`` (year), ``pair_ended`` (first year the pair is no longer together; the year
    after the last simulated year for pairs still together), ``pair_separated`` (bool: ended by
    separation, not by a mate leaving the fertile window or the end of the years).
    Births (``b`` rows, by year): ``birth_pair`` (row of the spells), ``birth_year``; with twins
    ``co_twin`` (position in the births of the co-twin, -1 none) and ``twin_mz``.
    """

    pair_female: np.ndarray
    pair_male: np.ndarray
    pair_formed: np.ndarray
    pair_ended: np.ndarray
    pair_separated: np.ndarray
    birth_pair: np.ndarray
    birth_year: np.ndarray
    n_mates: np.ndarray
    years: np.ndarray
    year_stats: np.ndarray            # (years, 5): unmated females, unmated males, mated females
    #                                   after matching, pairs formed, separations
    diagnostics: dict = field(default_factory=dict)
    co_twin: np.ndarray | None = None
    twin_mz: np.ndarray | None = None

    @property
    def mother(self) -> np.ndarray:
        return self.pair_female[self.birth_pair]

    @property
    def father(self) -> np.ndarray:
        return self.pair_male[self.birth_pair]

    @property
    def n_births(self) -> int:
        return int(self.birth_pair.size)


class _Grow:
    """Append-only int64/float/bool columns with amortized growth."""

    def __init__(self, cap: int, **dtypes) -> None:
        self.n = 0
        self.cols = {k: np.zeros(max(cap, 16), dt) for k, dt in dtypes.items()}

    def append(self, **vals) -> np.ndarray:
        k = len(next(iter(vals.values())))
        need = self.n + k
        for name, a in self.cols.items():
            if need > a.size:
                b = np.zeros(max(need, 2 * a.size), a.dtype)
                b[: self.n] = a[: self.n]
                self.cols[name] = a = b
            a[self.n:need] = vals[name]
        idx = np.arange(self.n, need)
        self.n = need
        return idx

    def __getitem__(self, name):
        return self.cols[name][: self.n]

    def raw(self, name):
        return self.cols[name]


class YearlyMating(Spec, kind="yearly"):
    """The yearly mating model (module docstring), usable wherever a `Mating` is.

    Tables are indexed from their first entry and their last value continues: age tables over
    ``age_window[0], age_window[0] + 1, ...``; pair-age tables over years since the pair formed
    ``0, 1, ...``; the parity table over the number of earlier offspring of both mates
    ``0, 1, ...``. A one-value table is a constant.

    Parameters
    ----------
    age_window : (int, int)
        First and last fertile age (both sexes).
    propensity_first, propensity_again : tuple of float
        Mating propensity ``eta`` (log scale) by age, of the never mated and of the mated
        before (`eta_from_rate` converts a yearly mating probability). Default: a yearly
        probability of 0.2 at every age.
    propensity_sd : float
        SD of a persistent individual term added to ``eta`` (0: none).
    male_age_shift : float
        Males follow the propensity tables of a female this many years younger.
    separation : tuple of float
        Yearly probability that a mate pair separates, by the age of the pair (``f_delta``):
        ``separation[0]`` in the pair's first year at risk (the year after it formed), the last
        entry from then on.
    fertility_level : float
        ``nu``; the starting value of the solve under ``size="target"`` and ``"exact"``, the
        value used under ``size="free"``.
    fertility_by_age, fertility_by_pair_age, fertility_by_parity : tuple of float
        ``f_b`` by the mother's age, by the age of the pair, by earlier offspring of both mates.
    fertility_year_after_birth, fertility_decay_after_birth : float
        Birth spacing (D-0226): a factor ``f(tau)`` of the yearly birth chance by ``tau``, the
        whole calendar years since the mother's last birth (``tau = 1``: the calendar year right
        after it). ``f(1) = fertility_year_after_birth`` (``a`` in [0, 1]); ``f(tau) =
        exp(-fertility_decay_after_birth (tau - 2))`` for ``tau >= 2`` (``b >= 0``), so ``f(2) = 1``.
        Before her first birth the factor is one. The default ``a = 0, b = 0`` is a hard minimum
        of two calendar years between a mother's births; ``a = 1, b = 0`` is no spacing rule.
    fecundity_sd : float
        SD of log fecundity ``phi`` (lognormal with mean one; 0: all one).
    affinity : Affinity, optional
        The matching-variable part of the pair weight; None is random mating (given age and
        history).
    relatedness_penalty : float
        ``lambda`` of the pair weight, applied to the expected relatedness ``pi`` (twice the
        kinship) of the pair, traced ``relatedness_depth`` generations up.
    avoid_relatives : int, optional
        Forbid pairs at least as related as a relative of this degree (kinship
        ``2^-(degree+1)``, as `Mating.avoid_relatives`).
    size : {"target", "exact", "free"}
        The target is the next generation's size, the context's ``sizes.sum()`` (the
        population's `Population.target_size`; per generation, not per year).
        ``"target"`` (default): soft size regulation, ``nu`` set so the expected number of
        offspring equals the target, the realized number random around it. ``"exact"``: births
        drawn with a fixed total, exactly the target (``nu`` raised until at least the target is
        born, then the surplus births, a few, removed at random). ``"free"``: ``nu`` as given,
        no regulation.
    scale : {"year", "none"}
        ``"year"`` (default): the matching-variable part of the weights is scaled to average one
        over each year's unmated female-male pairs, so the propensities alone set how often
        individuals mate; ``"none"``: unscaled.
    sweeps : int
        Heat-bath sweeps per sex and year.
    candidates : Candidates
        Candidate sets of the matching (how it scales).
    founder_birth_year : (float, float)
        Mean and SD of the birth years drawn for adults that have none (normally the founders),
        rounded to whole years.
    birth_years : {"stationary", "exact"}
        The children's recorded birth years (the ``"birth_year"`` attribute, on which the next
        generation's mating runs). ``"stationary"`` (default): a child born in year ``t`` of
        its parents' calendar is recorded at the generation's mean year plus ``s`` times its
        mother's deviation from her generation's female mean plus her age at the birth minus
        the mean age at birth, with ``s`` solved each generation so the spread of birth years
        stays that of the adults (`_stationary_years`). Sibling spacing through the mother,
        mates' age gaps and every age within a generation's own mating stay exact; parent-child
        gaps regress on the parent's deviation (slope ``s - 1``). The year in the parents'
        calendar is kept as the attribute ``"birth_year_mating"`` (what the mate-pair history's
        years are on). ``"exact"``: the mechanism's years, ``t`` itself; the spread of birth
        years within a generation then grows from one generation to the next.
    twins : Twins, optional
        Each birth is a twin birth with probability ``mz + dz`` (identical with probability
        ``mz / (mz + dz)``); the target is divided by ``1 + mz + dz``.
    overrides : dict of str to dict, optional
        Per-generation changes: ``{"3": {"fertility_level": 0.4}}`` changes the inputs of the
        mating of generation 3's adults (which makes generation 4). Keys are the adults'
        generation; values are fields of this class. A rule (a function of the generation) is
        given by tabulating it: ``{str(t): rule(t) for t in range(G)}``.
    """

    age_window: tuple[int, int] = (16, 50)
    propensity_first: tuple[float, ...] = (round(eta_from_rate(0.2), 6),)
    propensity_again: tuple[float, ...] = (round(eta_from_rate(0.2), 6),)
    propensity_sd: float = 0.0
    male_age_shift: float = 0.0
    separation: tuple[float, ...] = (0.02,)
    fertility_level: float = 0.3
    fertility_by_age: tuple[float, ...] = (1.0,)
    fertility_by_pair_age: tuple[float, ...] = (1.0,)
    fertility_by_parity: tuple[float, ...] = (1.0,)
    fertility_year_after_birth: float = 0.0
    fertility_decay_after_birth: float = 0.0
    fecundity_sd: float = 0.0
    affinity: Affinity | None = None
    relatedness_penalty: float = 0.0
    relatedness_depth: int = 3
    avoid_relatives: int | None = None
    size: Literal["target", "exact", "free"] = "target"
    scale: Literal["year", "none"] = "year"
    sweeps: int = 3
    candidates: Candidates = Candidates()
    founder_birth_year: tuple[float, float] = (0.0, 6.0)
    birth_years: Literal["stationary", "exact"] = "stationary"
    twins: Twins | None = None
    overrides: dict[str, dict] | None = None

    def validate(self):
        a0, a1 = self.age_window
        if not 0 <= a0 <= a1:
            raise ValueError(f"age_window must be (first, last) with 0 <= first <= last, got {self.age_window}")
        for name in ("propensity_first", "propensity_again", "separation", "fertility_by_age",
                     "fertility_by_pair_age", "fertility_by_parity"):
            v = getattr(self, name)
            if len(v) == 0 or not np.all(np.isfinite(v)):
                raise ValueError(f"{name} must be a non-empty tuple of finite numbers")
        for name in ("separation",):
            v = np.asarray(getattr(self, name))
            if np.any((v < 0) | (v > 1)):
                raise ValueError(f"{name} must hold probabilities in [0, 1]")
        for name in ("fertility_by_age", "fertility_by_pair_age", "fertility_by_parity"):
            if np.any(np.asarray(getattr(self, name)) < 0):
                raise ValueError(f"{name} must be >= 0")
        if self.fertility_level <= 0:
            raise ValueError("fertility_level must be > 0")
        if not 0.0 <= self.fertility_year_after_birth <= 1.0:
            raise ValueError("fertility_year_after_birth must be in [0, 1]")
        if not (self.fertility_decay_after_birth >= 0.0 and math.isfinite(self.fertility_decay_after_birth)):
            raise ValueError("fertility_decay_after_birth must be a finite number >= 0")
        if self.propensity_sd < 0 or self.fecundity_sd < 0:
            raise ValueError("propensity_sd and fecundity_sd must be >= 0")
        if self.relatedness_penalty < 0:
            raise ValueError("relatedness_penalty must be >= 0")
        if self.relatedness_depth < 1:
            raise ValueError("relatedness_depth must be >= 1")
        if self.avoid_relatives is not None and self.avoid_relatives < 1:
            raise ValueError("avoid_relatives must be a degree >= 1")
        if self.sweeps < 1:
            raise ValueError("sweeps must be >= 1")
        if self.founder_birth_year[1] < 0:
            raise ValueError("founder_birth_year SD must be >= 0")
        if self.overrides:
            names = {f for f in self.__dataclass_fields__} - {"overrides"}
            for key, ch in self.overrides.items():
                if not str(key).lstrip("-").isdigit():
                    raise ValueError(f"overrides keys are generations, got {key!r}")
                bad = set(ch) - names
                if bad:
                    raise ValueError(f"overrides[{key!r}] changes unknown fields {sorted(bad)}")

    # -- per-generation inputs -----------------------------------------------------------------

    def for_generation(self, t: int) -> "YearlyMating":
        """The inputs in force for the mating of generation ``t``'s adults."""
        if not self.overrides or str(int(t)) not in self.overrides:
            return self
        ch = dict(self.overrides[str(int(t))])
        return self.replace(overrides=None, **ch)

    def spacing_factor(self, years: int) -> np.ndarray:
        """The birth-spacing factor ``f(tau)`` for ``tau = 0 .. years`` whole calendar years since
        the mother's last birth: ``f(0) = 0`` (one birth per calendar year; a second birth the
        same year never arises), ``f(1) = fertility_year_after_birth``, ``f(tau) =
        exp(-fertility_decay_after_birth (tau - 2))`` for ``tau >= 2``. ``years`` is the length of
        the fertile window, the largest ``tau`` possible."""
        tau = np.arange(max(int(years), 2) + 1, dtype=np.float64)
        f = np.exp(-float(self.fertility_decay_after_birth) * (tau - 2.0))
        f[0] = 0.0
        f[1] = float(self.fertility_year_after_birth)
        f[2] = 1.0
        return f

    @property
    def needs_pedigree(self) -> bool:
        return self.relatedness_penalty > 0 or self.avoid_relatives is not None

    def max_relatedness(self) -> float:
        """Threshold of ``pi`` from ``avoid_relatives`` (inf when none)."""
        if self.avoid_relatives is None:
            return np.inf
        return 2.0 * 2.0 ** -(int(self.avoid_relatives) + 1) * (1 - 1e-9)

    def trace_depth(self) -> int:
        d = int(self.relatedness_depth)
        if self.avoid_relatives is not None:
            d = max(d, math.ceil(int(self.avoid_relatives) / 2))
        return d

    # -- one generation on arrays --------------------------------------------------------------

    def simulate(self, sex, birth_year, rng: np.random.Generator, *, target: float | None = None,
                 read: Callable[[str], np.ndarray] | None = None,
                 ancestors: AncestorTable | None = None, penalty=None,
                 record: bool = True) -> YearlyOutcome:
        """Run one generation of the mechanism.

        Parameters
        ----------
        sex : (n,) int
            0 female, 1 male.
        birth_year : (n,) float
            Birth years (floored to whole years).
        rng : numpy.random.Generator
        target : float, optional
            Target of the expected number of offspring (``size="target"``); default ``n``.
        read : callable, optional
            ``read(name) -> (n,)`` values of a matching variable (needed with an affinity).
        ancestors : AncestorTable, optional
            One row per individual (needed for the relatedness penalty and ``avoid_relatives``).
        penalty : float or (n,) array, optional
            Per-individual ``lambda_i`` (default ``relatedness_penalty``).
        """
        t0 = time.perf_counter()
        sex = np.asarray(sex, dtype=np.int8)
        n = sex.size
        by = np.floor(np.asarray(birth_year, dtype=np.float64)).astype(np.int64)
        if by.shape != (n,):
            raise ValueError("birth_year needs one value per individual")
        amin, amax = int(self.age_window[0]), int(self.age_window[1])
        L = amax - amin + 1
        eta1 = _table(self.propensity_first, L)
        eta2 = _table(self.propensity_again, L)
        sep_t = np.asarray(self.separation, dtype=np.float64)
        fem = np.flatnonzero(sex == 0)
        mal = np.flatnonzero(sex == 1)
        eta_ind = rng.normal(0.0, self.propensity_sd, n) if self.propensity_sd > 0 else np.zeros(n)
        sd = self.fecundity_sd
        phi = np.exp(rng.normal(-0.5 * sd * sd, sd, n)) if sd > 0 else np.ones(n)
        shift_m = int(round(self.male_age_shift))

        # matching variables
        aff = self.affinity
        if aff is not None and aff.dim:
            if read is None:
                raise ValueError("an affinity needs read= to give the matching variables")
            Z = aff.values(read, sex)
            B, Gf, Gm = aff.matrices()
            quad = np.where(sex == 0, 0.5 * np.einsum("na,ab,nb->n", Z, Gf, Z),
                            0.5 * np.einsum("na,ab,nb->n", Z, Gm, Z))
            names, widths = list(aff.variables), aff.widths()
        else:
            Z, B, quad, names, widths = None, None, np.zeros(n), [], None
        use_rel = self.needs_pedigree
        if use_rel and ancestors is None:
            ancestors = AncestorTable.unrelated(n)
        lam = np.broadcast_to(np.asarray(self.relatedness_penalty if penalty is None else penalty,
                                         dtype=float), (n,))
        thr = self.max_relatedness()

        if n == 0 or fem.size == 0 or mal.size == 0:
            years = np.zeros(0, np.int64)
        else:
            years = np.arange(int(by.min()) + amin, int(by.max()) + amax + 1)
        P = _Grow(n, female=np.int64, male=np.int64, formed=np.int64, ended=np.int64,
                  separated=np.bool_)
        cur = -np.ones(n, np.int64)
        n_mates = np.zeros(n, np.int64)
        stats = np.zeros((years.size, 5), np.int64)
        samplers: dict[str, int] = {}
        scales = []
        for k, y in enumerate(years):
            age = y - by
            fertile = (age >= amin) & (age <= amax)
            # 1. separation
            fa = fem[cur[fem] >= 0]
            if fa.size:
                p = cur[fa]
                ma = P.raw("male")[p]
                out_w = ~fertile[fa] | ~fertile[ma]
                # a pair is at risk from the year after it formed (separation runs before
                # matching): its first year at risk takes separation[0] (audit batch 5, #21)
                dur = np.minimum(y - P.raw("formed")[p] - 1, sep_t.size - 1)
                sep = (rng.random(fa.size) < sep_t[dur]) & ~out_w
                out = sep | out_w
                P.raw("ended")[p[out]] = y
                P.raw("separated")[p[sep]] = True
                cur[fa[out]] = -1
                cur[ma[out]] = -1
                stats[k, 4] = int(sep.sum())
            # 2. matching
            uf = fem[(cur[fem] < 0) & fertile[fem]]
            um = mal[(cur[mal] < 0) & fertile[mal]]
            stats[k, 0], stats[k, 1] = uf.size, um.size
            if uf.size and um.size:
                ai_f = age[uf] - amin
                ai_m = np.clip(age[um] - shift_m - amin, 0, L - 1)
                ef = np.where(n_mates[uf] > 0, eta2[ai_f], eta1[ai_f]) + eta_ind[uf]
                em = np.where(n_mates[um] > 0, eta2[ai_m], eta1[ai_m]) + eta_ind[um]
                mf, info = sample_matching(
                    ef, em, None if Z is None else Z[uf], None if Z is None else Z[um], B,
                    quad[uf], quad[um], rng=rng, names=names, widths=widths,
                    candidates=self.candidates, scale=self.scale == "year", sweeps=self.sweeps,
                    ancestors=ancestors if use_rel else None, rows_f=uf, rows_m=um,
                    lam_f=lam[uf], lam_m=lam[um], max_relatedness=thr)
                samplers[info["sampler"]] = samplers.get(info["sampler"], 0) + 1
                if Z is not None:
                    scales.append(info["scale"])
                got = mf >= 0
                a, b = uf[got], um[mf[got]]
                if a.size:
                    ids = P.append(female=a, male=b, formed=np.full(a.size, y),
                                   ended=np.full(a.size, -1), separated=np.zeros(a.size, bool))
                    cur[a] = ids
                    cur[b] = ids
                    n_mates[a] += 1
                    n_mates[b] += 1
                stats[k, 3] = a.size
            stats[k, 2] = int((cur[fem] >= 0).sum())
        end_year = int(years[-1]) + 1 if years.size else 0
        ended = P["ended"].copy()
        ended[ended < 0] = end_year
        pf, pm, pstart = P["female"].copy(), P["male"].copy(), P["formed"].copy()
        t1 = time.perf_counter()

        # 3. reproduction over the pair-years
        lengths = ended - pstart
        E = int(lengths.sum())
        e_pair = np.repeat(np.arange(pf.size, dtype=np.int64), lengths)
        e_year = np.repeat(pstart, lengths) + (np.arange(E) - np.repeat(np.cumsum(lengths) - lengths,
                                                                        lengths))
        order = np.argsort(e_year, kind="stable")
        e_pair, e_year = np.ascontiguousarray(e_pair[order]), np.ascontiguousarray(e_year[order])
        fa_t = _table(self.fertility_by_age, L)
        fd_t = np.asarray(self.fertility_by_pair_age, dtype=np.float64)
        fn_t = np.asarray(self.fertility_by_parity, dtype=np.float64)
        fs_t = self.spacing_factor(L)
        twin_rate = 0.0 if self.twins is None else float(self.twins.rate)
        goal = (float(n) if target is None else float(target)) / (1.0 + twin_rate)

        def run(nu, seed, collect=True):
            return K._reproduce(e_pair, e_year, pf, pm, pstart, by, phi, float(nu), fa_t, amin,
                                fd_t, fn_t, fs_t, n, int(seed), collect)

        nu = float(self.fertility_level)
        diag: dict = {"target": None, "expected": None, "solve_iterations": 0}
        if self.size in ("target", "exact") and E > 0 and goal > 0:
            seeds = rng.integers(2 ** 31 - 1, size=2)
            expected = 0.0
            for it in range(40):
                # the solve reads only the expected number: no birth records (count only)
                expected = float(np.mean([run(nu, s, False)[3] for s in seeds]))
                if expected <= 0:
                    break
                new = nu * goal / expected
                diag["solve_iterations"] = it + 1
                if abs(new / nu - 1) < 1e-5:
                    nu = new
                    break
                nu = new
            diag["target"] = float(goal * (1.0 + twin_rate))
            diag["expected"] = float(expected * (1.0 + twin_rate))
        seed = rng.integers(2 ** 31 - 1)
        twin_seed = rng.integers(2 ** 31 - 1)

        def draw(nu):
            bp, byr, nb, _ = run(nu, seed)
            tw = mz = None
            if self.twins is not None and twin_rate > 0 and nb:
                r2 = np.random.default_rng(twin_seed)
                tw = r2.random(nb) < twin_rate
                mz = (r2.random(nb) * twin_rate < self.twins.mz) & tw
            return bp[:nb].copy(), byr[:nb].copy(), int(nb), tw, mz

        bp, byr, nb, tw, mz = draw(nu)
        if self.size == "exact" and E > 0 and goal > 0:
            # births with a fixed total: the same uniforms (common random numbers) at a fertility
            # level moved until at least the target is born, close above it; the surplus births
            # are then removed at random, single births first
            want = int(round(goal * (1.0 + twin_rate)))
            tol = max(1, int(1e-3 * want))
            best = None
            for it in range(40):
                count = nb + (0 if tw is None else int(tw.sum()))
                if count >= want and (best is None or count < best[0]):
                    best = (count, nu, (bp, byr, nb, tw, mz))
                if want <= count <= want + tol:
                    break
                step = want / max(count, 1)
                nu *= step if count >= want else max(step, 1.0 + 1e-3)
                bp, byr, nb, tw, mz = draw(nu)
            if best is None:
                raise RuntimeError(f"size='exact': could not reach {want} births; the mating "
                                   "history has too few pair-years")
            count, nu, (bp, byr, nb, tw, mz) = best
            surplus = count - want
            if surplus:
                single = np.flatnonzero(~tw) if tw is not None else np.arange(nb)
                if single.size < surplus:   # pragma: no cover - nearly every birth a twin birth
                    raise RuntimeError("size='exact': too few single births to remove the surplus")
                keep = np.ones(nb, bool)
                keep[rng.choice(single, surplus, replace=False)] = False
                bp, byr = bp[keep], byr[keep]
                if tw is not None:
                    tw, mz = tw[keep], mz[keep]
                nb = int(keep.sum())
            diag["removed_births"] = int(surplus)
        co_twin = twin_mz = None
        if tw is not None:
            first = np.arange(nb)
            extra = np.flatnonzero(tw)
            bp = np.concatenate([bp, bp[extra]])
            byr = np.concatenate([byr, byr[extra]])
            co_twin = -np.ones(bp.size, np.int64)
            co_twin[extra] = nb + np.arange(extra.size)
            co_twin[nb + np.arange(extra.size)] = first[extra]
            twin_mz = -np.ones(bp.size, np.int8)
            twin_mz[extra] = mz[extra].astype(np.int8)
            twin_mz[nb + np.arange(extra.size)] = mz[extra].astype(np.int8)
            o = np.argsort(byr, kind="stable")
            inv = np.empty_like(o)
            inv[o] = np.arange(o.size)
            bp, byr = bp[o], byr[o]
            co_twin = np.where(co_twin[o] >= 0, inv[np.maximum(co_twin[o], 0)], -1)
            twin_mz = twin_mz[o]
        t2 = time.perf_counter()
        diag.update({
            "n": int(n), "fertility_level": float(nu), "births": int(bp.size),
            "pairs": int(pf.size), "separations": int(P["separated"].sum()),
            "pair_years": E, "years": [int(years[0]), int(years[-1])] if years.size else None,
            "samplers": samplers,
            "pair_term_scale_mean": float(np.mean(scales)) if scales else None,
            "ever_mated": float((n_mates > 0).mean()) if n else 0.0,
            "time_matching": t1 - t0, "time_reproduction": t2 - t1,
        })
        return YearlyOutcome(pair_female=pf, pair_male=pm, pair_formed=pstart, pair_ended=ended,
                             pair_separated=P["separated"].copy(), birth_pair=bp, birth_year=byr,
                             n_mates=n_mates, years=years, year_stats=stats if record else
                             np.zeros((0, 5), np.int64), diagnostics=diag, co_twin=co_twin,
                             twin_mz=twin_mz)

    # -- the Mating interface ------------------------------------------------------------------

    def pair(self, ctx):
        """Run the mating of ``ctx``'s adults for one generation; returns a `MatingResult`.

        The target size is ``ctx.sizes.sum()``. Each child is born in its mother's mating deme;
        deme sizes are not held (location enters mating through the affinity, ``"x"``/``"y"``).
        Unions are the mate-pair spells (childless ones included; ``union_round`` is the
        spell's rank among the mother's spells of the generation). The result carries the
        children's birth years, the mate-pair history, and the adults' birth years when they had
        none and were drawn here.
        """
        from ...population.mate_history import MatePairHistory
        from ..context import MatingResult
        from ..model import _sex_by_deme

        g = ctx.generation
        model = self.for_generation(g - 1)
        rng = ctx.streams.get("mating", g, 0)
        n = ctx.n
        drawn = None
        by = None
        if "birth_year" in ctx.sources:
            by = np.asarray(ctx.sources["birth_year"], dtype=np.float64)[ctx.individuals]
            if not np.all(np.isfinite(by)):
                by = None if np.isnan(by).all() else by
                if by is not None:
                    raise ValueError("some adults have no birth year; the yearly mating model "
                                     "needs every adult's")
        if by is None:
            mean, sd = model.founder_birth_year
            r = ctx.streams.get("mating_birth_years", g)
            by = np.round(r.normal(mean, sd, n)) if sd > 0 else np.full(n, float(round(mean)))
            drawn = by.astype(np.float64)
        mean_by = float(by.mean()) if n else 0.0

        def read(name):
            if name == "age":
                return mean_by - by
            if name in ("x", "y") and name not in ctx.sources and getattr(ctx, "coords", None) is not None:
                if ctx.values is None or name not in ctx.values.traits():
                    return np.asarray(ctx.coords, dtype=np.float64)[ctx.mating_deme, "xy".index(name)]
            return ctx.values_of(name)

        anc = None
        if model.needs_pedigree:
            anc = ancestor_table(ctx.pedigree, ctx.individuals, model.trace_depth())
        out = model.simulate(ctx.sex, by, rng, target=float(ctx.sizes.sum()), read=read,
                             ancestors=anc)
        ind = ctx.individuals
        mo_pos, fa_pos = out.mother, out.father
        deme = ctx.mating_deme[mo_pos].astype(np.int32)
        order = np.lexsort((out.birth_year, deme))
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        child_union = out.birth_pair[order].astype(np.int64)
        deme = deme[order]
        year = out.birth_year[order].astype(np.float64)
        year_mating = None
        by_diag = None
        if model.birth_years == "stationary" and year.size:
            year_mating = year
            year, by_diag = _stationary_years(year, by[mo_pos[order]], by, ctx.sex)
        co_twin = twin_mz = None
        if out.co_twin is not None:
            co = out.co_twin[order]
            co_twin = np.where(co >= 0, inv[np.maximum(co, 0)], -1).astype(np.int64)
            twin_mz = out.twin_mz[order].astype(np.int8)
        sex = _sex_by_deme(deme, ctx.n_demes, ctx.streams, g)       # deme is sorted
        if co_twin is not None:
            second = np.flatnonzero((twin_mz == 1) & (co_twin >= 0) & (co_twin < np.arange(co_twin.size)))
            sex[second] = sex[co_twin[second]]
        U = out.pair_female.size
        um, uf = ind[out.pair_female], ind[out.pair_male]
        # rank of each spell among its mother's spells (spells are in order of formation)
        o = np.argsort(out.pair_female, kind="stable")
        fs = out.pair_female[o]
        start = np.r_[0, np.flatnonzero(fs[1:] != fs[:-1]) + 1] if U else np.zeros(0, np.int64)
        rank_sorted = np.arange(U) - np.repeat(start, np.diff(np.r_[start, U])) if U else np.zeros(0, np.int64)
        rnd = np.empty(U, np.int32)
        rnd[o] = rank_sorted
        history = MatePairHistory(
            female=um, male=uf, formed=out.pair_formed.astype(np.float64),
            separated=np.where(out.pair_separated, out.pair_ended, np.nan).astype(np.float64))
        d = out.diagnostics
        diag = {"generation": g, "model": "yearly", "n_adults": n, "n_unions": int(U),
                "n_offspring": int(child_union.size), "yearly": _jsonable(d), "pooled": None}
        if by_diag is not None:
            diag["birth_years"] = by_diag
        if model.twins is not None and co_twin is not None:
            diag["twins"] = {"twin_births": int((co_twin > np.arange(co_twin.size)).sum()),
                             "mz_pairs": int(((twin_mz == 1) & (co_twin > np.arange(co_twin.size))).sum())}
        return MatingResult(
            generation=g, union_mother=um, union_father=uf, union_round=rnd,
            union_deme=ctx.mating_deme[out.pair_female].astype(np.int32),
            union_n_offspring=np.bincount(child_union, minlength=U).astype(np.int32),
            mother=um[child_union], father=uf[child_union], union=child_union, sex=sex,
            deme=deme, diagnostics=diag, co_twin=co_twin, twin_mz=twin_mz, birth_year=year,
            adult_birth_year=drawn, history=history, birth_year_mating=year_mating)


def _stationary_years(t, by_mother, by_adults, sex_adults):
    """Recorded birth years of a stationary spread (``birth_years="stationary"``).

    A child born in year ``t`` of its parents' calendar, to a mother of recorded year ``b`` and
    age ``a = t - b`` at the birth, is recorded at ``mean(t) + s d + (a - mean(a))``, ``d`` the
    mother's deviation from the mean year of her generation's females (the forward
    `BirthYearModel` convention of sex-specific means). ``s`` solves ``Var(s d + a) = V`` over
    the births, ``V`` the variance of the adults' recorded years, so the spread stays constant
    across generations. When the ages at birth alone spread wider (``Var(a) > V`` beyond what a
    negative covariance with ``d`` can offset), ``s = 0`` and the spread becomes theirs, which
    then holds in later generations. The recorded year is
    ``t`` shifted by a whole number of years per mother, so siblings through the mother keep
    their spacing exactly and years stay whole. Returns the years and diagnostics.
    """
    t = np.asarray(t, dtype=np.float64)
    b = np.asarray(by_mother, dtype=np.float64)
    fem = np.asarray(sex_adults) == 0
    mu_f = float(by_adults[fem].mean()) if fem.any() else float(by_adults.mean())
    d = b - mu_f
    a = t - b
    V = float(np.var(by_adults))
    A, B = float(np.var(d)), float(np.var(a))
    C = float(np.mean((d - d.mean()) * (a - a.mean())))
    s = 0.0
    if A > 0:
        disc = C * C - A * (B - V)
        if disc >= 0:
            s = float(np.clip((-C + np.sqrt(disc)) / A, 0.0, 1.0))
    shift = np.rint(t.mean() - a.mean() + s * d - b)
    year = t + shift
    gap = year - b
    return year, {"lineage_weight": s, "target_sd": float(np.sqrt(V)),
                  "sd": float(year.std()), "sd_exact": float(t.std()),
                  "mother_gap_mean": float(gap.mean()), "mother_gap_sd": float(gap.std()),
                  "mother_gap_below_14": float((gap < 14).mean()),
                  "reachable": bool(A > 0 and C * C - A * (B - V) >= 0)}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x
