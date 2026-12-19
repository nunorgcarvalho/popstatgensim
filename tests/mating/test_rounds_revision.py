"""Revision 2 of the rounds model (`Mating.revision`) against revision 1, which the released
``uk_1900_1970`` versions and ``assortative@1`` keep (audit batch 5 #4, #19, #20).

#4: the matching rounds are nested, so the number of mates follows the survival curve ``q``.
#19: the assortment index is standardized within each sex.
#20: the preset offspring pmfs split children over three or more mates by a uniform composition.
"""

from __future__ import annotations

import hashlib
from math import comb

import numpy as np
import pytest
from helpers.mating import context, founders

from popstatgensim.mating import Assortment, Mating, Offspring, Partners
from popstatgensim.mating import presets as P
from popstatgensim.mating.pairing import GroupState, pair_group
from popstatgensim.mating.presets import UK_1970_Q, _composition, _compositions

N = 20_000


def _mates_per_person(q, nested, n_f=N // 2, n_m=N // 2, seed=1, r=0.0):
    """Number of mates of every female and male of one group paired under ``q``."""
    rng = np.random.default_rng(seed)
    n = n_f + n_m
    females, males = np.arange(n_f), np.arange(n_f, n)
    v = rng.normal(size=n)
    st = GroupState.new(n, len(q))
    gp = pair_group(females, males, v, v, r, q, rng, state=st, forbid_cycles=True,
                    nested=nested)
    k = np.bincount(np.concatenate([gp.female, gp.male]), minlength=n)
    return k[females], k[males], gp


# --- #4: nested rounds ---------------------------------------------------------------------------

def test_number_of_mates_follows_the_survival_curve():
    """P(K >= k + 1) = q[k] for every k, within sampling error (the audit's toy: uk_1970 q,
    20,000 adults). Round sizes are stochastically rounded, so the binomial SE bounds it."""
    for seed in (1, 2):
        kf, km, _ = _mates_per_person(UK_1970_Q, nested=True, seed=seed)
        for K in (kf, km):
            for k, qk in enumerate(UK_1970_Q):
                se = np.sqrt(qk * (1 - qk) / K.size) + 1e-4
                assert abs(np.mean(K >= k + 1) - qk) < 4 * se, (seed, k)
            assert K.max() == len(UK_1970_Q)
            e_kk = np.mean(K * (K - 1.0))
            assert e_kk == pytest.approx(Partners(q=UK_1970_Q).expected_k_km1(), rel=0.05)


def test_revision_1_draws_every_round_from_everyone():
    """The released behavior: P(K >= 2) above q[1], P(K >= 3) far below q[2], nobody at 4."""
    kf, _, _ = _mates_per_person(UK_1970_Q, nested=False, seed=1)
    assert np.mean(kf >= 2) > UK_1970_Q[1] + 0.02
    assert np.mean(kf >= 3) < 0.5 * UK_1970_Q[2]
    assert np.mean(kf >= 4) < 0.1 * UK_1970_Q[3]


def test_later_rounds_draw_from_the_previous_rounds_unions():
    _, _, gp = _mates_per_person((1.0, 0.5, 0.2), nested=True, n_f=4000, n_m=4000, seed=3)
    for k in (1, 2):
        prev = gp.round == k - 1
        cur = gp.round == k
        assert np.isin(gp.female[cur], gp.female[prev]).all()
        assert np.isin(gp.male[cur], gp.male[prev]).all()


def test_the_sex_in_excess_keeps_its_unpaired_out_of_later_rounds():
    """Only the people paired in round 0 enter later rounds; among them K follows q."""
    q = (1.0, 0.4, 0.2)
    kf, km, _ = _mates_per_person(q, nested=True, n_f=12_000, n_m=8_000, seed=4)
    assert np.all(km >= 1)
    assert np.sum(kf == 0) == 4000
    paired = kf[kf > 0]
    for k, qk in enumerate(q):
        assert np.mean(paired >= k + 1) == pytest.approx(qk, abs=4 * np.sqrt(qk * (1 - qk) / 8000)
                                                         + 1e-4)


def test_mating_revision_routes_to_the_nested_rounds():
    ind, _, values = founders(N, 5)
    out = {}
    for rev in (1, 2):
        m = Mating(partners=Partners(q=UK_1970_Q), revision=rev)
        res = m.pair(context(ind, values, seed=6))
        k = np.bincount(np.concatenate([res.union_mother, res.union_father]), minlength=N)
        out[rev] = np.mean(k >= 3)
    assert out[2] == pytest.approx(UK_1970_Q[2], abs=0.006)
    assert out[1] < 0.5 * UK_1970_Q[2]


def test_revision_is_validated_and_round_trips():
    with pytest.raises(ValueError, match="revision"):
        Mating(revision=3)
    with pytest.raises(ValueError, match="revision"):
        Mating(revision=True)
    m = Mating(revision=1)
    assert Mating.from_dict(m.to_dict()).revision == 1
    assert Mating().revision == 2 and Mating().to_dict()["revision"] == 2


#: sha256 (first 16 hex digits) of the unions that revision 1 forms on `_golden_pairs`, recorded
#: with the code the released profiles were made with (integration 83f2a2b): revision 1 must
#: keep drawing exactly these.
GOLDEN_REV1 = "fa83decaf46a05c3"


def _golden_pairs(revision):
    ind, _, values = founders(4000, 9)
    y = np.asarray(values.get("y")).copy()
    y[ind.sex == 1] += 0.5          # a sex difference, so the standardization matters
    values.set_generation("y", None, 0, y)
    m = Mating(assortment=Assortment(on="y", r=0.6), partners=Partners(q=UK_1970_Q),
               offspring=Offspring.preset("uk_1970") if revision == 2
               else Offspring.pmf(P.UK_1970_OFFSPRING_PMF_REV1), revision=revision)
    res = m.pair(context(ind, values, seed=10))
    h = hashlib.sha256()
    for a in (res.union_mother, res.union_father, res.union_round, res.union_n_offspring,
              res.mother, res.father, res.sex):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def test_revision_1_reproduces_the_released_draws():
    assert _golden_pairs(1) == GOLDEN_REV1
    assert _golden_pairs(2) != GOLDEN_REV1


# --- #19: the index is standardized within each sex ----------------------------------------------

def _shifted_sexes(shift, r, revision, seed=7):
    ind, _, values = founders(N, seed)
    y = np.asarray(values.get("y")).copy()
    y[ind.sex == 1] += shift
    values.set_generation("y", None, 0, y)
    res = Mating(assortment=Assortment(on="y", r=r), revision=revision).pair(
        context(ind, values, seed=seed + 1))
    return float(np.corrcoef(y[res.union_mother], y[res.union_father])[0, 1])


def test_within_sex_standardization_realizes_r_under_a_sex_difference():
    """A 2-SD sex gap (the audit's case): revision 2 realizes r; revision 1 attenuates to
    ``r s / sqrt(r^2 s^2 + 1 - r^2)``, ``s^2`` a sex's share of the pooled variance."""
    r, shift = 0.5, 2.0
    s2 = 1.0 / (1.0 + (shift / 2) ** 2)
    pooled = r * np.sqrt(s2) / np.sqrt(r * r * s2 + 1 - r * r)
    assert _shifted_sexes(shift, r, 2) == pytest.approx(r, abs=0.02)
    assert _shifted_sexes(shift, r, 1) == pytest.approx(pooled, abs=0.02)
    assert pooled < r - 0.1


def test_index_without_a_sex_difference_still_realizes_r():
    assert _shifted_sexes(0.0, 0.6, 2) == pytest.approx(0.6, abs=0.02)


# --- #20: uniform compositions -------------------------------------------------------------------

@pytest.mark.parametrize("extra,k", [(2, 3), (3, 4), (4, 3)])
def test_compositions_are_uniform(extra, k):
    """Every composition of ``extra`` into ``k`` non-negative parts has probability
    ``1 / C(extra + k - 1, k - 1)``, vectorized and one at a time."""
    n = 60_000
    n_comp = comb(extra + k - 1, k - 1)
    rng = np.random.default_rng(11)
    rows = _compositions(np.full(n, extra), k, rng)
    assert np.all(rows.sum(axis=1) == extra) and rows.min() >= 0
    _, counts = np.unique(rows, axis=0, return_counts=True)
    assert counts.size == n_comp
    se = np.sqrt(n / n_comp * (1 - 1 / n_comp))
    assert np.all(np.abs(counts - n / n_comp) < 5 * se)
    one = np.array([_composition(extra, k, rng) for _ in range(6000)])
    _, counts = np.unique(one, axis=0, return_counts=True)
    assert counts.size == n_comp
    assert np.all(np.abs(counts - 6000 / n_comp) < 5 * np.sqrt(6000 / n_comp))


def test_compositions_mix_row_sizes():
    rows = _compositions(np.array([0, 1, 5, 2]), 3, np.random.default_rng(0))
    assert rows.shape == (4, 3)
    assert rows.sum(axis=1).tolist() == [0, 1, 5, 2] and rows.min() >= 0


def test_revision_1_split_is_not_uniform():
    """What #20 found: with 2 children beyond one each over 3 pairs, sorted independent cuts
    give (0, 2, 0) probability 2/9 and (0, 0, 2) 1/9; uniform is 1/6 each."""
    rng = np.random.default_rng(2)
    extra, k, n = 2, 3, 90_000
    cuts = np.sort(rng.integers(0, extra + 1, size=(n, k - 1)), axis=1)
    parts = np.diff(np.concatenate([np.zeros((n, 1), int), cuts, np.full((n, 1), extra)],
                                   axis=1), axis=1)
    assert np.mean(np.all(parts == [0, 2, 0], axis=1)) == pytest.approx(2 / 9, abs=0.006)
    assert np.mean(np.all(parts == [0, 0, 2], axis=1)) == pytest.approx(1 / 9, abs=0.006)
    new = _compositions(np.full(n, extra), k, rng)
    for comp in ([0, 2, 0], [0, 0, 2]):
        assert np.mean(np.all(new == comp, axis=1)) == pytest.approx(1 / 6, abs=0.006)


def test_preset_tables_of_each_revision():
    assert P.offspring_preset("uk_1970", 1) == P.UK_1970_OFFSPRING_PMF_REV1
    assert P.offspring_preset("ukb_parents", 2) == P.UKB_PARENTS_OFFSPRING_PMF
    assert Offspring.preset("uk_1970").to_dict() == Offspring.pmf(P.UK_1970_OFFSPRING_PMF).to_dict()
    with pytest.raises(ValueError, match="revision"):
        P.offspring_preset("uk_1970", 3)
    # the two revisions differ only through people with three or more mates and more children
    d = np.abs(np.subtract(P.UK_1970_OFFSPRING_PMF, P.UK_1970_OFFSPRING_PMF_REV1))
    assert 0 < d.max() < 5e-3


@pytest.mark.slow
def test_stored_tables_are_their_derivations():
    np.testing.assert_allclose(P.derive_uk_1970_offspring_pmf(revision=1),
                               P.UK_1970_OFFSPRING_PMF_REV1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(P.derive_ukb_parents_offspring_pmf(P.UKB_PARENTS_Q, revision=1),
                               P.UKB_PARENTS_OFFSPRING_PMF_REV1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(P.derive_ukb_parents_offspring_pmf(P.UKB_PARENTS_Q),
                               P.UKB_PARENTS_OFFSPRING_PMF, rtol=0, atol=1e-12)


# -- decoding records made before the field existed (D-0250) --------------------------------------

def _strip_revision(pop: dict) -> dict:
    """A completed population spec as it was stored before ``Mating.revision`` existed."""
    pop = dict(pop)
    pop["mating"] = {k: v for k, v in pop["mating"].items() if k != "revision"}
    pop["schedule"] = [{**ph, "mating": {k: v for k, v in ph["mating"].items() if k != "revision"}}
                       if ph.get("mating") is not None else ph for ph in pop["schedule"]]
    return pop


def _pedigree(spec):
    from popstatgensim.study import run_study

    ped = run_study(spec, measure=False).population.pedigree
    return np.concatenate([np.asarray(ped.mother), np.asarray(ped.father), np.asarray(ped.sex)])


def test_a_mating_record_without_revision_is_revision_1():
    assert Mating().revision == 2
    assert Mating.from_dict({}).revision == 1
    assert Mating.from_dict(Mating().to_dict()).revision == 2
    assert Mating.from_dict(Mating(revision=1).to_dict()).revision == 1
    from popstatgensim.mating.model import as_mating

    assert as_mating({}).revision == 2                       # a dict given in code is new input
    assert as_mating({}, record=True).revision == 1          # a stored population's spec


def test_a_sheet_without_revision_completes_to_2():
    from popstatgensim.study import complete

    sheet = {"population": {"genome": {"kind": "unlinked_sites", "n_sites": 20},
                            "founders": {"kind": "independent", "n": 60},
                            "mating": {"partners": {"q": [1.0, 0.2]}},
                            "schedule": [{"generations": 1},
                                         {"generations": 1, "mating": {"partners": {"q": [1.0]}}}]}}
    pop = complete(sheet)["population"]
    assert pop["mating"]["revision"] == 2 and pop["schedule"][1]["mating"]["revision"] == 2


def test_a_stored_released_expansion_without_revision_runs_revision_1():
    """A study of a released profile completed before the field existed (its spec has no
    ``revision``) still decodes to revision 1 and simulates the released population."""
    from popstatgensim.study import StudySpec, complete

    sheet = {"population": {"profile": {"ref": "uk_1900_1970@1", "n_per_generation": 600},
                            "seed": 7}}
    done = complete(sheet)
    assert done["population"]["mating"]["revision"] == 1
    stored = {**done, "population": _strip_revision(done["population"])}
    assert "revision" not in stored["population"]["mating"]
    assert StudySpec.from_dict(stored).population.mating.revision == 1
    released = _pedigree(done)
    np.testing.assert_array_equal(_pedigree(stored), released)
    corrected = {**done, "population": {**done["population"],
                                        "mating": {**done["population"]["mating"], "revision": 2}}}
    assert not np.array_equal(_pedigree(corrected), released)    # the check can tell them apart
