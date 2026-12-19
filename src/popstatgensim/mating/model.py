"""The mating model: who pairs with whom, and how many offspring each pair has (design section 8)."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import numpy as np

from ..core.spec import Spec
from .assortment import Assortment, standardize
from .context import MatingContext, MatingResult
from .offspring import EqualOffspring, Offspring
from .pairing import GroupState, pair_group
from .partners import Partners
from .twins import Twins

__all__ = ["Mating", "as_mating", "kinship_threshold"]

log = logging.getLogger(__name__)


def kinship_threshold(degree: int) -> float:
    """Kinship of a degree-``degree`` relative, ``2 ** -(degree + 1)``.

    Degree 1: parent-offspring and full siblings (1/4); 2: half siblings, grandparents, avuncular,
    double first cousins (1/8); 3: first cousins (1/16); 4: half first cousins (1/32); 5: second
    cousins (1/64).
    """
    return 2.0 ** -(int(degree) + 1)


class Mating(Spec):
    """Mate choice, partner number and offspring numbers; run per mating deme.

    Parameters
    ----------
    assortment : Assortment, optional
        Assortative mating; None (default) is random mating.
    partners : Partners
        Number of mates per individual (default monogamy).
    offspring : Offspring
        Offspring-count model (default :meth:`Offspring.equal`).
    avoid_relatives : int, optional
        Forbid pairs whose pedigree kinship is at least that of a relative of this degree,
        ``2 ** -(degree + 1)``: 1 = no parent-offspring or full-sibling pairs, 2 = also half sibs
        (and anything at kinship 1/8), 3 = also first cousins, ... Kinship is computed relative
        to a base generation ``ceil(degree / 2)`` generations above the adults (the depth at
        which a same-generation relative of that degree has its common ancestors), so older
        inbreeding does not count towards the threshold.
    forbid_cycles : bool
        Keep the mate graph of a generation a forest (D-0006): no chain of matings closes on
        itself, which makes mate-chain relationships unique.
    repair_window : int
        How many following rank positions a rejected pair may swap with (default 32; see
        :mod:`popstatgensim.mating.pairing` for why it does not scale with deme size).
    twins : Twins, optional
        Twin births among the children of a union (`mating.Twins`; stream ``("twins", g)``).
        None (default): no twins, and nothing is drawn for them.
    revision : {1, 2}
        Revision of the rounds model (name provisional). 2 (default): the matching rounds are
        nested, so the number of mates follows ``partners.q``
        (:mod:`popstatgensim.mating.pairing`), and the assortment index is standardized within
        each sex, so the mates' correlation is ``assortment.r`` whatever the sexes' means and
        spreads (`Assortment.index_values`). 1: the behavior of the released ``uk_1900_1970``
        versions 1-7 and ``assortative@1``, kept only to reproduce them, with two known
        deviations (audit batch 5): every round after the first drew its participants from all
        adults, so ``P(K >= 3)`` came out at about a quarter of ``q[2]`` and nobody had four
        mates (#4); and the index was standardized over both sexes pooled, which attenuates the
        mates' correlation when the sexes differ in mean or spread, e.g. a realized 0.897 for
        ``r = 0.9`` on age with a 3-year gap (#19). A stored record without ``revision`` (a
        population spec completed, or a population saved, before the field existed) decodes to
        1, the behavior it was made with (`from_dict`, D-0250); a study sheet that does not
        write it gets 2 (`study.complete`).

    Notes
    -----
    Every mating deme runs on its own stream ``("mating", g, deme)`` (sexes of its offspring on
    ``("sex", g, deme)``), so one deme's draws do not depend on another's.

    **Demes that lack a sex.** A deme with offspring to produce but no female or no male among
    the adults mating there cannot pair. All such demes are pooled: their adults form one mating
    group (stream ``("mating", g, D)``, ``D`` the number of demes) that produces all of their
    offspring, which are then assigned to those demes in their exact numbers at random, so every
    deme still produces exactly ``sizes[k]``. If the pooled adults still lack a sex, the group is
    widened to every adult of the generation, keeping the constraints (no repeat pair, no cycle)
    against the unions already formed in the demes; individuals may then have more mates than
    ``len(partners.q)``. A deme that has both sexes but forms no admissible union (every
    proposed pair too closely related under ``avoid_relatives``) is pooled the same way
    (``diagnostics["pooled"]["no_admissible_pair"]``). Unions of a pooled group have
    ``union_deme = -1``. Pooling is reported in ``diagnostics["pooled"]`` and logged as a warning. A deme of size 0 produces no
    offspring; its adults still pair, and their unions are childless.

    **Births drawn by the unions** (a structure with ``births="unions"``, read from
    ``ctx.births``). The demes have no quotas: adults pair within their mating deme, those left
    without a partner there (including every adult of a deme that lacks a sex or an admissible
    pair) pair among themselves in one group (stream ``("mating", g, D)``; ``union_deme = -1``),
    and the generation's ``sum(sizes)`` offspring are allocated over all unions at once (stream
    ``("mating", g, D + 1)``), so the children per union follow ``offspring`` as in one
    population. A child is born in its union's deme (for a union of the singles' group, the
    mother's mating deme). ``diagnostics["pooled"]`` has ``scope="singles"``.
    """

    assortment: Assortment | None = None
    partners: Partners = Partners()
    offspring: Offspring = EqualOffspring()
    avoid_relatives: int | None = None
    forbid_cycles: bool = True
    repair_window: int = 32
    twins: Twins | None = None
    revision: int = 2

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        """As `Spec.from_dict`, except that a dict without ``revision`` is a record made before
        the field existed and decodes to revision 1 (D-0250); ``Mating()`` itself defaults to 2."""
        if isinstance(data, Mapping) and "revision" not in data:
            data = {**data, "revision": 1}
        return super().from_dict(data, _loc=_loc)

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        if self.twins is None:      # a model without twins keeps the dict (and digests) it had
            del out["twins"]
        return out

    def validate(self):
        if self.avoid_relatives is not None and self.avoid_relatives < 1:
            raise ValueError(f"avoid_relatives must be a degree >= 1, got {self.avoid_relatives}")
        if self.repair_window < 0:
            raise ValueError("repair_window must be >= 0")
        if isinstance(self.revision, bool) or self.revision not in (1, 2):
            raise ValueError(f"revision must be 1 or 2, got {self.revision!r}")

    # ------------------------------------------------------------------------------------------

    def _relatives_fn(self, ctx: MatingContext):
        if self.avoid_relatives is None:
            return None
        ped = ctx.pedigree
        thr = kinship_threshold(self.avoid_relatives) * (1 - 1e-9)
        # degree d is reached through ancestors ceil((d + 1) / 2) generations up (double first
        # cousins, degree 2, share grandparents; audit batch 5, #14)
        depth = math.ceil((self.avoid_relatives + 1) / 2)
        gen = np.asarray(ped.generation)[ctx.individuals]
        gmin = int(gen.min()) if ctx.n else 0
        base = gmin - depth
        base = None if base < 0 else base
        anc = _ancestors_at_depth(ped, ctx.individuals, min(depth, gmin)) \
            if ctx.n and gen.max() == gmin else None

        def make(members: np.ndarray):
            glob = ctx.individuals[members]

            def relatives(a, b):
                if anc is None:  # adults from several generations: exact kinship for every pair
                    return ped.kinship(glob[a], glob[b], base_generation=base) >= thr
                out = np.zeros(a.size, bool)
                if anc.shape[1] == 0:  # founders: unrelated by definition
                    return out
                cand = np.flatnonzero(_share_any(anc[members[a]], anc[members[b]]))
                if cand.size:
                    out[cand] = ped.kinship(glob[a[cand]], glob[b[cand]], base_generation=base) >= thr
                return out
            return relatives
        return make

    def pair(self, ctx: MatingContext) -> MatingResult:
        """Pair the adults of ``ctx`` and allocate offspring; see the class docstring."""
        assort = self.assortment if self.assortment is not None else Assortment()
        r = float(assort.r)
        fidx, midx = assort.index_values(ctx, by_sex=self.revision >= 2)
        fert = None
        if self.offspring.fertility is not None:
            src, coef = self.offspring.fertility
            fert = (standardize(ctx.values_of(src)), float(coef))
        rel_maker = self._relatives_fn(ctx)
        q = self.partners.q
        D = ctx.n_demes
        g = ctx.generation

        # births="unions": pair within demes, then allocate the generation's offspring over all
        # unions at once (`_allocate_jointly`), so each deme's births are its couples' own draws
        joint = ctx.births == "unions"
        groups = []  # (key, members (global positions in ctx), quota, deme labels or None)
        deficient = []
        # the adults grouped by deme once (stable, so each deme's members stay in order)
        by_deme = np.argsort(ctx.mating_deme, kind="stable")
        bounds = _deme_bounds(ctx.mating_deme[by_deme], D)
        for k in range(D):
            members = by_deme[bounds[k]:bounds[k + 1]]
            sx = ctx.sex[members]
            viable = bool((sx == 0).any() and (sx == 1).any())
            if viable:
                groups.append((k, members, None if joint else int(ctx.sizes[k]), None))
            elif (members.size > 0) if joint else (ctx.sizes[k] > 0):
                deficient.append(k)

        results, pooled_info, failed = [], None, []
        for key, members, quota, _ in groups:
            res = self._run_group(ctx, key, members, quota, None, r, fidx, midx, fert,
                                  rel_maker, q, seed_edges=None)
            if res is None:  # every proposed pair was rejected (relatives): pool it
                failed.append(key)
            else:
                results.append(res)
        if failed:
            deficient = sorted(deficient + failed)
        if joint:
            # births="unions": no quota to fill. Adults left without a partner in their deme
            # (the sexes are unbalanced by chance in small demes, and demes may lack a sex) pair
            # among themselves across the whole map, as if they moved to find a partner, so
            # the share of adults in a union is that of one large population.
            paired = np.zeros(ctx.n, bool)
            for res in results:
                paired[res["mother_pos"]] = True
                paired[res["father_pos"]] = True
            singles = np.flatnonzero(~paired)
            sx = ctx.sex[singles]
            res = None
            if (sx == 0).any() and (sx == 1).any():
                res = self._run_group(ctx, D, singles, None, np.zeros(0, np.int32), r, fidx,
                                      midx, fert, rel_maker, q, seed_edges=None)
            if res is not None:
                results.append(res)
            pooled_info = {"demes": [int(k) for k in sorted(set(deficient) | set(failed))],
                           "scope": "singles", "no_admissible_pair": [int(k) for k in failed],
                           "n_females": int((sx == 0).sum()), "n_males": int((sx == 1).sum()),
                           "n_unions": 0 if res is None else int(res["mother_pos"].size)}
        elif deficient:
            members = np.flatnonzero(np.isin(ctx.mating_deme, deficient))
            sx = ctx.sex[members]
            labels = np.repeat(np.array(deficient, np.int32), ctx.sizes[deficient])
            res = None
            scope = "deficient"
            if (sx == 0).any() and (sx == 1).any():
                res = self._run_group(ctx, D, members, int(labels.size), labels, r, fidx, midx,
                                      fert, rel_maker, q, seed_edges=None)
            if res is None:
                scope = "generation"
                members = np.arange(ctx.n)
                sx = ctx.sex
                if not ((sx == 0).any() and (sx == 1).any()):
                    raise ValueError(f"generation {g - 1} has no female or no male adult; "
                                     "nobody can mate")
                seed = None
                if results:
                    seed = (np.concatenate([x["mother_pos"] for x in results]),
                            np.concatenate([x["father_pos"] for x in results]))
                res = self._run_group(ctx, D, members, int(labels.size), labels, r, fidx, midx,
                                      fert, rel_maker, q, seed_edges=seed)
                if res is None:
                    raise ValueError(f"generation {g - 1}: no admissible pair is left to produce "
                                     f"the offspring of demes {deficient}")
            results.append(res)
            pooled_info = {"demes": [int(k) for k in deficient], "scope": scope,
                           "no_admissible_pair": [int(k) for k in failed],
                           "n_females": int((sx == 0).sum()), "n_males": int((sx == 1).sum()),
                           "n_offspring": int(labels.size), "rounds": res["diag"]["rounds"],
                           "offspring": res["diag"]["offspring"]}
            log.warning("generation %d: demes %s lack a female or a male, or an admissible pair; "
                        "their %d offspring come from a pooled group (%s)", g, deficient, labels.size,
                        "their adults" if scope == "deficient" else "the whole generation")
        if joint:
            if not results:
                raise ValueError(f"generation {g - 1}: no union formed; nobody can have children")
            self._allocate_jointly(ctx, results, fert)
        return self._assemble(ctx, results, pooled_info)

    def _allocate_jointly(self, ctx, results, fert) -> None:
        """births="unions": allocate the generation's ``sum(sizes)`` offspring over the unions of
        every group at once (stream ``("mating", g, D + 1)``), as in one deme; each child is born
        in its union's deme (the mother's mating deme for a union of the singles' group)."""
        rng = ctx.streams.get("mating", ctx.generation, ctx.n_demes + 1)
        N = int(ctx.sizes.sum())
        mo = np.concatenate([res["mother_pos"] for res in results])
        fa = np.concatenate([res["father_pos"] for res in results])
        if fert is not None:
            z, coef = fert
            w = np.exp(coef * 0.5 * (z[mo] + z[fa]))
        else:
            w = np.ones(mo.size)
        counts, info = self.offspring.allocate(N, w, rng)
        start = 0
        for res in results:
            U = res["mother_pos"].size
            c = counts[start:start + U]
            start += U
            union_deme = (ctx.mating_deme[res["mother_pos"]] if res["diag"]["deme"] < 0
                          else np.full(U, res["diag"]["deme"], np.int32))
            child_union = np.repeat(np.arange(U, dtype=np.int64), c)
            res["counts"] = c
            res["child_union"] = child_union
            res["child_deme"] = union_deme[child_union].astype(np.int32)
            res["diag"]["n_offspring"] = int(c.sum())
            res["diag"]["offspring"] = {"mode": info["mode"], "joint": True}

    def _run_group(self, ctx, key, members, quota, labels, r, fidx, midx, fert, rel_maker, q,
                   seed_edges):
        """Pair one group and allocate its quota; None if it formed no union but has a quota."""
        rng = ctx.streams.get("mating", ctx.generation, key)
        n_g = members.size
        local_sex = ctx.sex[members]
        females = np.flatnonzero(local_sex == 0)
        males = np.flatnonzero(local_sex == 1)
        max_mates = len(q)
        state_seed = None
        if seed_edges is not None:
            # members are all adults here (positions == local ids)
            a, b = seed_edges
            counts = np.bincount(np.concatenate([a, b]), minlength=n_g) if a.size else np.zeros(1, int)
            max_mates += int(counts.max())
            state_seed = (a, b)
        state = GroupState.new(n_g, max_mates)
        if state_seed is not None and state_seed[0].size:
            state.add_edges(*state_seed)
        relatives = None if rel_maker is None else rel_maker(members)
        pairs = pair_group(females, males, fidx[members], midx[members], r, q, rng,
                           state=state, forbid_cycles=self.forbid_cycles,
                           window=self.repair_window, relatives=relatives,
                           nested=self.revision >= 2)
        mo_pos, fa_pos = members[pairs.female], members[pairs.male]
        U = mo_pos.size
        if quota is None:   # births="unions": pair only; `_allocate_jointly` allocates
            if U == 0:
                return None
            return {"mother_pos": mo_pos, "father_pos": fa_pos, "round": pairs.round,
                    "union_deme": np.full(U, key if labels is None else -1, np.int32),
                    "diag": {"deme": int(key) if labels is None else -1,
                             "n_females": int(females.size), "n_males": int(males.size),
                             "rounds": [s.to_dict() for s in pairs.rounds]}}
        if U == 0 and quota > 0:
            return None  # the caller pools this group's quota
        if fert is not None:
            z, coef = fert
            w = np.exp(coef * 0.5 * (z[mo_pos] + z[fa_pos]))
        else:
            w = np.ones(U)
        counts, info = (self.offspring.allocate(quota, w, rng) if U
                        else (np.zeros(0, np.int32), {"mode": self.offspring.kind,
                                                      "n_repaired": 0, "tv_distortion": 0.0}))
        child_union = np.repeat(np.arange(U, dtype=np.int64), counts)
        rng.shuffle(child_union)
        if labels is None:
            child_deme = np.full(child_union.size, key, np.int32)
        else:
            child_deme = rng.permutation(labels).astype(np.int32)
        diag = {"deme": int(key) if labels is None else -1, "n_females": int(females.size),
                "n_males": int(males.size), "n_offspring": int(quota),
                "rounds": [s.to_dict() for s in pairs.rounds],
                "offspring": {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                              for k, v in info.items()}}
        return {"mother_pos": mo_pos, "father_pos": fa_pos, "round": pairs.round,
                "union_deme": np.full(U, key if labels is None else -1, np.int32),
                "counts": counts, "child_union": child_union, "child_deme": child_deme,
                "diag": diag}

    def _assemble(self, ctx, results, pooled_info) -> MatingResult:
        ind = ctx.individuals
        um, uf, ur, ud, un = [], [], [], [], []
        cu, cd = [], []
        offset = 0
        for res in results:
            um.append(ind[res["mother_pos"]])
            uf.append(ind[res["father_pos"]])
            ur.append(res["round"])
            ud.append(res["union_deme"])
            un.append(res["counts"])
            cu.append(res["child_union"] + offset)
            cd.append(res["child_deme"])
            offset += res["mother_pos"].size
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
        um, uf = cat(um, np.int64), cat(uf, np.int64)
        child_union, child_deme = cat(cu, np.int64), cat(cd, np.int32)
        order = np.argsort(child_deme, kind="stable")
        child_union, child_deme = child_union[order], child_deme[order]

        sex = _sex_by_deme(child_deme, ctx.n_demes, ctx.streams, ctx.generation)

        diag = {"generation": ctx.generation, "n_adults": ctx.n, "n_unions": int(um.size),
                "n_offspring": int(child_union.size),
                "demes": [res["diag"] for res in results if res["diag"]["deme"] >= 0],
                "pooled": pooled_info}
        diag["rounds"] = _pool_rounds(results, len(self.partners.q))
        co_twin = twin_mz = None
        if self.twins is not None:
            co_twin, twin_mz, diag["twins"] = self.twins.draw(
                child_union, ctx.streams.get("twins", ctx.generation))
            second = np.flatnonzero((twin_mz == 1) & (co_twin < np.arange(co_twin.size)))
            sex[second] = sex[co_twin[second]]        # identical twins share their sex
        return MatingResult(
            generation=ctx.generation, union_mother=um, union_father=uf,
            union_round=cat(ur, np.int32), union_deme=cat(ud, np.int32),
            union_n_offspring=cat(un, np.int32), mother=um[child_union], father=uf[child_union],
            union=child_union, sex=sex, deme=child_deme, diagnostics=diag,
            co_twin=co_twin, twin_mz=twin_mz)


def _ancestors_at_depth(ped, individuals: np.ndarray, d: int) -> np.ndarray | None:
    """(n, 2**d) ancestors of each individual exactly ``d`` generations up (None if a parent is unknown).

    Used to screen pairs before exact kinship: two same-generation individuals have positive
    kinship relative to a base ``d`` generations up only if they share an ancestor at most ``d``
    generations up, and then they share one exactly ``d`` up (every shared ancestor's own
    ancestors are shared, down to the founders).
    """
    A = np.asarray(individuals, np.int64)[:, None]
    # genetic parents (`Pedigree.mz_alias`): children of identical twins share a parent
    mo = np.asarray(getattr(ped, "_kmother", ped.mother))
    fa = np.asarray(getattr(ped, "_kfather", ped.father))
    for _ in range(d):
        A = np.concatenate([mo[A], fa[A]], axis=1)
        if (A < 0).any():
            return None
    return A


def _share_any(A: np.ndarray, B: np.ndarray, block: int = 1 << 22) -> np.ndarray:
    """Row-wise: do rows ``A[t]`` and ``B[t]`` share any entry? (blocks bound the memory)"""
    k, w = A.shape
    out = np.zeros(k, bool)
    step = max(1, block // max(w * w, 1))
    for s in range(0, k, step):
        a, b = A[s:s + step], B[s:s + step]
        out[s:s + step] = (a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
    return out


def _deme_bounds(sorted_demes: np.ndarray, n_demes: int) -> np.ndarray:
    """Slice boundaries of demes ``0..n_demes-1`` in an array of deme labels sorted ascending:
    deme ``k`` is ``[bounds[k], bounds[k + 1])``."""
    return np.searchsorted(sorted_demes, np.arange(n_demes + 1), side="left")


def _sex_by_deme(sorted_demes: np.ndarray, n_demes: int, streams, generation: int) -> np.ndarray:
    """Offspring sexes, half male within each deme (`_half_male`, stream ``("sex", g, k)``),
    for offspring already sorted by deme; demes in ascending order, empty ones skipped."""
    sex = np.zeros(sorted_demes.size, np.int8)
    bounds = _deme_bounds(sorted_demes, n_demes)
    for k in np.flatnonzero(np.diff(bounds)):
        a, b = bounds[k], bounds[k + 1]
        sex[a:b] = _half_male(int(b - a), streams.get("sex", generation, int(k)))
    return sex


def _half_male(n: int, rng: np.random.Generator) -> np.ndarray:
    """Exactly ``n // 2`` males (plus one with probability 1/2 when ``n`` is odd), in random order."""
    n_male = n // 2 + (int(rng.random() < 0.5) if n % 2 else 0)
    sex = np.zeros(n, np.int8)
    sex[:n_male] = 1
    return rng.permutation(sex)


def _pool_rounds(results, n_rounds) -> list[dict]:
    out = []
    for k in range(n_rounds):
        rows = [s for res in results for s in res["diag"]["rounds"] if s["round"] == k]
        out.append({"round": k, "n_pairs": sum(s["n_pairs"] for s in rows),
                    "rejections": sum(s["rejections"] for s in rows),
                    "dropped": sum(s["dropped"] for s in rows)})
    return out


def as_mating(x, what: str = "mating", *, record: bool = False):
    """A mating model from a `Mating`, a `YearlyMating` or a dict for either (a dict with
    ``kind: yearly`` is a `YearlyMating`); None stays None. A rounds dict without ``revision`` is
    new input, revision 2, unless ``record`` (a stored spec, read as `Mating.from_dict`: 1)."""
    from collections.abc import Mapping

    from .yearly.model import YearlyMating

    if x is None or isinstance(x, (Mating, YearlyMating)):
        return x
    if isinstance(x, Mapping):
        if x.get("kind") == YearlyMating.kind:
            return YearlyMating.from_dict(x)
        if not record and "revision" not in x:
            x = {**x, "revision": 2}
        return Mating.from_dict(x)
    raise TypeError(f"{what} must be a Mating or a YearlyMating (or a dict for one), got "
                    f"{type(x).__name__}")
