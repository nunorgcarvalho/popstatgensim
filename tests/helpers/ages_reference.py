"""Reference copy of the birth-year draw during the run (`population.ages._run_generation`)
before its calibration loop was restructured for speed (loop invariants hoisted, each redraw
round's noise drawn once per generation). The restructured function must reproduce this one
bit for bit; tests compare the two. Keep it as is: it is the specification, not live code."""

from __future__ import annotations

import logging

import numpy as np

from popstatgensim.population.ages import (BIRTH_YEAR_ATTR, BirthYearModel, _RUN_STREAM,
                                           _lineage, _noise, _run_spacing, _sex_deviations)
from popstatgensim.core.rng import Streams

log = logging.getLogger(__name__)


def run_generation_reference(ind, model: BirthYearModel, g: int, streams: Streams) -> dict:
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

    def adjust(yr):
        """Pin the sexes' mean difference and the mean gap (see the docstring)."""
        yr = yr.copy()
        if both:
            gap = yr[fem].mean() - yr[~fem].mean() - 2.0 * half
            yr[fem] -= 0.5 * gap
            yr[~fem] += 0.5 * gap
        if yr.size:
            yr += mid_gap - float(np.mean(yr - 0.5 * (year[m] + year[p])))
        return yr

    def bad_of(yr):
        gm, gf = yr - year[m], yr - year[p]
        b = np.zeros(ch.size, dtype=bool)
        if model.min_parent_age is not None:
            b |= (gm < model.min_parent_age) | (gf < model.min_parent_age)
        if model.max_mother_age is not None:
            b |= gm > model.max_mother_age
        return b

    def draw(sd_i, sd_n):
        """The generation's years with interval and noise spreads ``sd_i``, ``sd_n`` (the same
        noise in every call)."""
        s_, V_ = _lineage(model, sd_i, sd_n, r_used)
        lin = s_ * (d[m] + d[p]) + w
        e = sd_n * z0
        yr = adjust(base + off + lin + e)
        bad = bad_of(yr)
        redrawn = bad.copy()
        rounds = 0
        while bad.any() and rounds < model.max_redraws:
            rounds += 1
            fresh = _noise(model, streams.get(_RUN_STREAM, g, rounds), ch.size)
            e[bad] = sd_n * fresh[bad]
            yr = adjust(base + off + lin + e)
            bad = bad_of(yr)
            redrawn |= bad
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
