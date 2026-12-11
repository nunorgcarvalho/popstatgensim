"""Candidate long-time-scale histories for stage 1b (D-0143), as the whole history seen from today.

Each candidate is an msprime.Demography in **present-day time**: generations ``[0, R)`` are the
short time scale's run-in (popstatgensim's own pedigree, stood in for here by a panmictic deme of
its measured effective size ``n_run``), ``R`` is the hand-off, and above it the long time scale.
Just above the hand-off the sampled deme has size ``n_handoff`` (D-0142: popstatgensim's
effective size). Published models keep their own times (model time 0 = today), so the hand-off
sits ``R`` generations into them.

Candidates:

* ``4A21``: stdpopsim ``AncientEurope_4A21``, ``Bronze`` deme, held at ``n_handoff`` from the
  hand-off back to its creation at 140 generations (its growth to hundreds of millions removed;
  D-0142's cap), then the published ancient structure.
* ``2T12``: stdpopsim ``OutOfAfrica_2T12`` (Tennessen et al. 2012), ``EUR`` deme, held at
  ``n_handoff`` back to 204.6 generations (its recent growth removed the same way), then the
  published out-of-Africa history.
* ``uk``: ``2T12``'s backbone with the recent epoch replaced: from ``n_handoff`` at the hand-off,
  exponential decline (backward in time) to ``n1`` at ``t1``, then exponential to the
  backbone's 9,279 at 204.6 generations; ``n1``, ``t1`` fitted to UK Biobank's IBD per pair.
  ``n1=None`` gives one exponential from ``n_handoff`` to 9,279 (Tennessen's growth, with the
  present size moved to the hand-off).
* ``ukstep``: as ``uk`` but the deme is held at ``n_handoff`` from the hand-off back to ``t1``
  (a bridge, as stage 1a's ``handoff_size`` holds the first epoch), then drops to ``n1`` and
  declines exponentially (backward) to the backbone's 9,279 at 204.6 generations.
"""
from __future__ import annotations

import math

import msprime
import numpy as np

T_2T12 = 204.6
N_2T12 = 9279.212349452768


def _model(mid):
    import stdpopsim
    m = stdpopsim.get_species("HomSap").get_demographic_model(mid)
    return m.model.copy() if hasattr(m.model, "copy") else m.model, m.mutation_rate


def build(cand: str, n_run: float, R: float = 50.0, n_handoff: float | None = None,
          n1: float | None = None, t1: float | None = None):
    """(demography, sampled deme, mutation rate) for candidate ``cand`` in present-day time."""
    n_h = float(n_run if n_handoff is None else n_handoff)
    if cand == "4A21":
        dem, mu = _model("AncientEurope_4A21")
        deme = "Bronze"
    elif cand in ("2T12", "uk", "ukstep"):
        dem, mu = _model("OutOfAfrica_2T12")
        deme = "EUR"
    else:
        raise ValueError(cand)
    dem[deme].initial_size = float(n_run)
    dem[deme].growth_rate = 0.0
    if R > 0:
        if cand == "uk":
            if n1 is None:
                g = math.log(n_h / N_2T12) / (T_2T12 - R)
                dem.add_population_parameters_change(R, initial_size=n_h, growth_rate=g,
                                                     population=deme)
            else:
                g1 = math.log(n_h / n1) / (t1 - R)
                g2 = math.log(n1 / N_2T12) / (T_2T12 - t1)
                dem.add_population_parameters_change(R, initial_size=n_h, growth_rate=g1,
                                                     population=deme)
                dem.add_population_parameters_change(t1, initial_size=n1, growth_rate=g2,
                                                     population=deme)
        elif cand == "ukstep":
            dem.add_population_parameters_change(R, initial_size=n_h, growth_rate=0.0,
                                                 population=deme)
            g2 = math.log(n1 / N_2T12) / (T_2T12 - t1)
            dem.add_population_parameters_change(t1, initial_size=n1, growth_rate=g2,
                                                 population=deme)
        else:
            dem.add_population_parameters_change(R, initial_size=n_h, growth_rate=0.0,
                                                 population=deme)
    dem.sort_events()
    return dem, deme, mu


def pair_density(dem, deme, t_max=3000.0, step=1.0):
    """Coalescence density f(t) of two lineages sampled in ``deme`` today, on a grid of
    generations up to ``t_max`` (segments of 2 cM and more from deeper are negligible)."""
    t = np.arange(0.0, t_max + step, step)
    dd = dem.debug()
    rates, P = dd.coalescence_rate_trajectory(t, lineages={deme: 2})
    f = rates * P
    return t, f, P


def ibd_counts(t, f, bands_cm, genome_cm=1000.0):
    """Expected segments per **diploid** pair per ``genome_cm`` cM with length in each band (cM):
    four haplotype pairs, each with ``int f(t) 2t (e^{-2tu} - e^{-2tv}) dt`` per Morgan."""
    G = genome_cm / 100.0
    out = []
    for lo, hi in bands_cm:
        u, v = lo / 100.0, hi / 100.0
        h = f * 2.0 * t * (np.exp(-2.0 * t * u) - np.exp(-2.0 * t * v))
        out.append(4.0 * G * float(np.trapezoid(h, t)))
    return out


def ibd_by_depth(t, f, lo, hi, edges):
    """Share of the band's expected segments whose common ancestor lies in each depth interval."""
    u, v = lo / 100.0, hi / 100.0
    h = f * 2.0 * t * (np.exp(-2.0 * t * u) - np.exp(-2.0 * t * v))
    tot = float(np.trapezoid(h, t))
    res = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t <= b)
        res.append(float(np.trapezoid(h[m], t[m])) / tot if m.sum() > 1 else 0.0)
    return res


def uk_graph(n1: float, bridge: float, R: float = 50.0, n_handoff: float = 1.0e6) -> dict:
    """The UK-fitted history as a one-deme demes graph in **hand-off time** (time 0 = the
    hand-off, ``R`` generations before today), for ``founders.Coalescent(demography=...)``.
    ``2T12``'s European line without its African deme (no split, no migration): held at the
    hand-off size for ``bridge`` generations (Coalescent's ``handoff_size`` sets it), then
    ``n1``, declining backward exponentially to 9,279 at 204.6 generations before today, then
    Tennessen et al.'s bottleneck sizes, then the ancestral African sizes."""
    s = lambda t: t - R          # noqa: E731  present-day time -> hand-off time
    return {"time_units": "generations", "demes": [{"name": "UK", "epochs": [
        {"end_time": s(5920.0), "start_size": 7310.0},
        {"end_time": s(2040.0), "start_size": 14474.0},
        {"end_time": s(920.0), "start_size": 1861.0},
        {"end_time": s(T_2T12), "start_size": 1032.0, "end_size": N_2T12},
        {"end_time": float(bridge), "start_size": N_2T12, "end_size": float(n1)},
        {"end_time": 0.0, "start_size": float(n_handoff)}]}]}
