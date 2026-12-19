"""Named long-time-scale histories shipped with the package, and the run-in time offset (D-0152).

A **named history** is a demes graph written in **time before today** (generations), with the
deme the founders are sampled from, its mutation rate and the conditions it was fitted under.
`founders.Coalescent(model="uk_fitted@1", runin=R, ...)` uses one: the graph is shifted by the
run-in length ``R`` (`shift_graph`), so the hand-off sits ``R`` generations before today and the
history stays fixed in time before today whatever ``R`` is. Names carry a version (``@k``);
a released name is never changed, so a recipe that names it stays reproducible.

`dtwf_window` applies the rule for the discrete-time Wright-Fisher window (D-0152): the window
ends after the last steep size change of the sampled demes above the hand-off.

Histories:

* ``uk_fitted@1`` (**provisional**; stage 1b, ``validation/deep_time/stage1b_fit.md``): Tennessen
  et al. (2012)'s European line (stdpopsim ``OutOfAfrica_2T12``, one deme, its African deme and
  migration dropped) with a recent epoch fitted to UK Biobank's IBD per pair by length: the
  hand-off size up to 60 generations before today (with a 50-generation run-in, a 10-generation
  bridge), then 115,000 declining backward exponentially to 9,279 at 204.6 generations,
  Tennessen's sizes above. Mutation rate 2.36e-8. Valid for cohorts near 20,000 with a
  50-generation run-in, until the short time scale gets a size trajectory (M52-design option B).
* ``uk_fitted@2`` (**provisional**; stage 2, ``validation/deep_time/stage2.md``): one
  effective-size curve for both time scales (``handoff="curve"``, D-0169), log-linear between
  knots (`UK_FITTED_2_KNOTS`), fitted to UK Biobank's hap-IBD calls by length; run-in 30
  generations (D-0175). The run-in's sizes come from the same curve (`runin_census`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

__all__ = ["History", "HISTORIES", "history", "is_named", "uk_graph", "uk_graph_v2", "curve_graph",
           "shift_graph", "runin_census", "runin_target_sizes", "handoff_founders",
           "EW_BIRTHS_PER_GENERATION", "ew_births_shape", "UK_FITTED_2_KNOTS",
           "dtwf_window", "adaptive_dtwf_window",
           "STEEP_RATE", "DTWF_STEP", "DEFAULT_SHORT_DTWF_WINDOW", "ADAPTIVE_DTWF_THRESHOLD"]

#: A size change is steep when its log-ratio is at least this times its age above the hand-off:
#: an exponential epoch at a rate of at least 1% per generation, or a step by a factor ``f`` at
#: ``t`` generations above the hand-off with ``ln f >= 0.01 t``.
STEEP_RATE = 0.01
#: The window is rounded up past the last steep change to a multiple of this many generations.
DTWF_STEP = 50.0
#: Default short DTWF window (generations above the hand-off) for early-handoff histories.
DEFAULT_SHORT_DTWF_WINDOW = 30.0
#: Default lineage-density threshold ``k_t / (2 N_t) < threshold`` for adaptive DTWF stopping.
ADAPTIVE_DTWF_THRESHOLD = 0.02

# Tennessen et al. (2012), stdpopsim OutOfAfrica_2T12, European line (generations before today)
_T_EUR_GROWTH = 204.6
_N_EUR_GROWTH = 9279.212349452768


@dataclasses.dataclass(frozen=True)
class History:
    """A named history: ``graph`` is a demes graph (dict form) in time before today."""

    name: str
    deme: str
    graph: dict[str, Any]
    mutation_rate: float
    status: str
    fitted_runin: float
    max_runin: float
    description: str
    source: str
    allow_exact_handoff: bool = False
    default_dtwf_window: float | str | None = None
    preserve_growth_at_handoff: bool = False
    #: ``"placeholder"``: the epoch just above the hand-off is a stand-in that `Coalescent`
    #: overwrites with the hand-off size (D-0142, version 1). ``"curve"``: one effective-size
    #: curve over the whole time axis, read by both time scales (D-0169): `Coalescent` keeps it
    #: as written above the hand-off, and the run-in follows it below
    #: (`population.SizeTrajectory.from_history`), so the hand-off is continuous by construction.
    handoff: str = "placeholder"

    def size_at(self, t: float) -> float:
        """Effective size of the sampled deme ``t`` generations before today."""
        import demes

        g = self.__dict__.get("_resolved")
        if g is None:
            g = demes.Builder.fromdict(dict(self.graph)).resolve()
            object.__setattr__(self, "_resolved", g)
        t = float(t)
        if t < 0:
            raise ValueError(f"t must be >= 0, got {t}")
        for ep in g[self.deme].epochs:
            if ep.end_time <= t <= ep.start_time:
                return _size_at(ep, t)
        raise ValueError(f"time {t} is outside deme {self.deme}")

    def notes(self, runin: float | None) -> list[str]:
        """Notes for a build record: the status, and a run-in that differs from the fit's."""
        out = []
        if self.status == "provisional":
            out.append(f"history {self.name} is provisional: {self.description}")
        if runin is not None and float(runin) != self.fitted_runin:
            out.append(f"history {self.name} was fitted with a {self.fitted_runin:g}-generation "
                       f"run-in; this run-in is {float(runin):g} generations")
        return out


def uk_graph(n1: float, bridge: float, runin: float = 50.0,
             placeholder: float = 600_000.0) -> dict:
    """The UK-fitted family of histories (stage 1b) as a one-deme demes graph in time before
    today: the hand-off size from the hand-off (``runin`` generations ago) for ``bridge``
    generations (``placeholder`` stands for it: `Coalescent` sets the hand-off size there,
    D-0142), then ``n1``, declining backward exponentially to 9,279 at 204.6 generations, then
    Tennessen et al.'s sizes. ``uk_fitted@1`` is ``n1=115_000, bridge=10, runin=50``."""
    t1 = float(runin) + float(bridge)
    if not 0 < t1 < _T_EUR_GROWTH:
        raise ValueError(f"runin + bridge must lie in (0, {_T_EUR_GROWTH}), got {t1}")
    return {"time_units": "generations", "demes": [{"name": "UK", "epochs": [
        {"end_time": 5920.0, "start_size": 7310.0},
        {"end_time": 2040.0, "start_size": 14474.0},
        {"end_time": 920.0, "start_size": 1861.0},
        {"end_time": _T_EUR_GROWTH, "start_size": 1032.0, "end_size": _N_EUR_GROWTH},
        {"end_time": t1, "start_size": _N_EUR_GROWTH, "end_size": float(n1)},
        {"end_time": 0.0, "start_size": float(placeholder)}]}]}


def uk_graph_v2(n_60: float = 115_000.0, n_0: float = 600_000.0,
                t_handoff: float = 60.0) -> dict:
    """UK-fitted history for earlier coalescent-to-forward hand-off at ``t_handoff`` (60)
    generations before today (~115k effective size), with exponential growth from ``n_60`` at
    ``t_handoff`` to ``n_0`` at time 0 so any run-in ``<= t_handoff`` (including exact
    ``runin = 60``) is supported cleanly."""
    if not 0 < t_handoff < _T_EUR_GROWTH:
        raise ValueError(f"t_handoff must lie in (0, {_T_EUR_GROWTH}), got {t_handoff}")
    return {"time_units": "generations", "demes": [{"name": "UK", "epochs": [
        {"end_time": 5920.0, "start_size": 7310.0},
        {"end_time": 2040.0, "start_size": 14474.0},
        {"end_time": 920.0, "start_size": 1861.0},
        {"end_time": _T_EUR_GROWTH, "start_size": 1032.0, "end_size": _N_EUR_GROWTH},
        {"end_time": float(t_handoff), "start_size": _N_EUR_GROWTH, "end_size": float(n_60)},
        {"end_time": 0.0, "start_size": float(n_60), "end_size": float(n_0)}]}]}


HISTORIES: dict[str, History] = {
    "uk_fitted@1": History(
        name="uk_fitted@1", deme="UK", graph=uk_graph(115_000.0, 10.0, 50.0),
        mutation_rate=2.36e-8, status="provisional", fitted_runin=50.0, max_runin=60.0,
        description="Tennessen et al.'s European line with a recent epoch fitted to UK Biobank's "
                    "IBD (115,000 at 60 generations before today, declining to 9,279 at 204.6); "
                    "valid for cohorts near 20,000 with a 50-generation run-in, pending a size "
                    "trajectory for the short time scale (D-0152)",
        source="validation/deep_time/stage1b_fit.md (section 6); D-0152"),
    "uk_handoff60@1": History(
        name="uk_handoff60@1", deme="UK", graph=uk_graph_v2(115_000.0, 600_000.0, 60.0),
        mutation_rate=2.36e-8, status="provisional", fitted_runin=60.0, max_runin=60.0,
        description="Tennessen et al.'s European line with earlier coalescent-to-forward hand-off "
                    "at t = 60 generations before today (~115,000 founders; 54 run-in + 6 census) "
                    "and default 30-generation DTWF window",
        source="PSGS-A1; stage1b_fit.md (section 6)",
        allow_exact_handoff=True,
        default_dtwf_window=DEFAULT_SHORT_DTWF_WINDOW,
        preserve_growth_at_handoff=True),
}


def curve_graph(knots, deme: str = "UK") -> dict:
    """A one-deme demes graph in time before today whose size is log-linear (exponential)
    between ``knots``, ``[(t, Ne), ...]`` with ``t`` increasing from 0 (today); the last knot
    must be Tennessen et al.'s European size at 204.6 generations (9,279), above which their
    sizes hold. The family of ``uk_fitted@2`` (D-0169)."""
    ks = [(float(t), float(n)) for t, n in knots]
    if ks[0][0] != 0.0:
        raise ValueError("the first knot must be at t = 0 (today)")
    if any(b[0] <= a[0] for a, b in zip(ks, ks[1:])):
        raise ValueError("knot times must increase")
    if ks[-1][0] != _T_EUR_GROWTH or abs(ks[-1][1] - _N_EUR_GROWTH) > 1e-6 * _N_EUR_GROWTH:
        raise ValueError(f"the last knot must be ({_T_EUR_GROWTH}, {_N_EUR_GROWTH})")
    if any(n <= 0 for _, n in ks):
        raise ValueError("sizes must be > 0")
    epochs = [{"end_time": 5920.0, "start_size": 7310.0},
              {"end_time": 2040.0, "start_size": 14474.0},
              {"end_time": 920.0, "start_size": 1861.0},
              {"end_time": _T_EUR_GROWTH, "start_size": 1032.0, "end_size": _N_EUR_GROWTH}]
    for (t0, n0), (t1, n1) in reversed(list(zip(ks, ks[1:]))):
        epochs.append({"end_time": t0, "start_size": n1, "end_size": n0})
    return {"time_units": "generations", "demes": [{"name": deme, "epochs": epochs}]}


#: Knots of ``uk_fitted@2`` (stage 2's curve F4; ``validation/deep_time/stage2.md``).
UK_FITTED_2_KNOTS = ((0.0, 610085.19120746), (20.0, 610085.19120746), (60.0, 337515.84660502657),
                     (120.0, 24299.847668656403), (_T_EUR_GROWTH, _N_EUR_GROWTH))

HISTORIES["uk_fitted@2"] = History(
    name="uk_fitted@2", deme="UK", graph=curve_graph(UK_FITTED_2_KNOTS),
    mutation_rate=2.36e-8, status="provisional", fitted_runin=30.0, max_runin=200.0,
    description="one effective-size curve for both time scales (D-0169): 610,085 over the last 20 "
                "generations, log-linear to 337,516 at 60, 24,300 at 120 and Tennessen et al.'s "
                "9,279 at 204.6, their sizes above; fitted to UK Biobank's hap-IBD calls at 2-4, "
                "4-6 and 6-10 cM (stage 2, curve F4; the bands fix integrals of the curve, not its "
                "shape); run-in 30 generations (D-0175)",
    source="validation/deep_time/stage2.md; D-0169, D-0174, D-0175",
    handoff="curve")


# -- the run-in's sizes from the curve (D-0169) ---------------------------------------------------

def _ne_curve(curve):
    """``curve`` as a function of time before today: a callable, or a named history."""
    if callable(curve):
        return curve
    return history(curve).size_at


#: Live births per generation in England and Wales, ``(mean birth year, births)``, latest
#: generation first (generation interval 29.5 years, the UK profile's; latest generation's
#: mean birth year 1985; a generation is the births within 14.75 years of its mean year).
#: Sources: ONS, "Birth summary tables, England and Wales: 2022", Table 1 (live births per
#: year, 1838-2022); before 1838, the 1911 Census of England and Wales, General Report, Table 1
#: (population at each census, 1801-1911) times the crude birth rate of 1838-1850 (32.4 per
#: 1,000, from the same two sources). Generation -5 is half, -6 and -7 wholly, census-based.
#: Births, not survivors to adulthood: survival rose over the period (an open refinement).
#: Script and data: ``validation/deep_time/stage2`` (D-0174).
EW_BIRTHS_PER_GENERATION = (
    (1985.0, 19338173), (1955.5, 22274561), (1926.0, 20760544), (1896.5, 26885411),
    (1867.0, 22587126), (1837.5, 14596044), (1808.0, 9469157), (1778.5, 6332692))


def ew_births_shape(k: int) -> float:
    """Births of the generation ``k`` before the latest over the latest's (`EW_BIRTHS_PER_GENERATION`)."""
    if not 0 <= int(k) < len(EW_BIRTHS_PER_GENERATION):
        raise ValueError(f"the births series covers generations 0..{len(EW_BIRTHS_PER_GENERATION) - 1} "
                         f"before the latest, got {k}")
    return EW_BIRTHS_PER_GENERATION[int(k)][1] / EW_BIRTHS_PER_GENERATION[0][1]


def runin_census(curve, runin: int, *, n_per_generation: int, handoff_ratio: float,
                 tail: int = 6, tail_shape="ew_births") -> dict[int, int]:
    """Census size of each run-in generation, ``{g: N}`` for ``g`` = 1..``runin``, from an
    effective-size curve (a named history with ``handoff="curve"``, or a function of time
    before today).

    Generation ``g`` is born ``runin - g`` generations before today. Above the tail its census
    is the curve's effective size then over ``handoff_ratio`` (Ne / N, D-0142). The last
    ``tail`` generations are the cohort layer, where relatives through the third degree are
    made (D-0174: ``tail = 6``, so the great-grandparents of the cohort's oldest members are
    in it): generation ``k`` before the latest has ``n_per_generation * shape(k)``, where
    ``shape`` is the real population's growth (``"ew_births"``: `ew_births_shape`, England and
    Wales births per generation), or a callable of ``k``, or None for a flat tail. The latest
    generation is ``n_per_generation`` (``n / yield``) either way, so the cohort's yield holds.
    Where the tail meets the curve the size steps; the step depends on the cohort's size and
    is accepted (D-0174). **Assumption**: Ne / N is the ratio measured at constant size (0.82
    for ``population:uk_1900_1970@5``); under growth it is to be checked."""
    if tail_shape == "ew_births":
        shape = ew_births_shape
    elif tail_shape is None:
        shape = lambda k: 1.0  # noqa: E731
    elif callable(tail_shape):
        shape = tail_shape
    else:
        raise ValueError(f"tail_shape must be 'ew_births', None or a callable, got {tail_shape!r}")
    R, K = int(runin), int(tail)
    if R < 1:
        raise ValueError(f"runin must be >= 1, got {runin}")
    if not 0 <= K <= R:
        raise ValueError(f"tail must be in 0..runin, got {tail}")
    if not handoff_ratio > 0:
        raise ValueError(f"handoff_ratio must be > 0, got {handoff_ratio}")
    ne = _ne_curve(curve)
    return {g: (max(1, int(round(int(n_per_generation) * float(shape(R - g))))) if g > R - K
                else max(1, int(round(float(ne(R - g)) / float(handoff_ratio)))))
            for g in range(1, R + 1)}


def handoff_founders(curve, runin: int, *, handoff_ratio: float) -> int:
    """Number of founders (the whole population at the hand-off, ``runin`` generations before
    today): the curve's effective size there over ``handoff_ratio``."""
    return max(1, int(round(float(_ne_curve(curve)(float(runin))) / float(handoff_ratio))))


def runin_target_sizes(curve, runin: int, *, n_per_generation: int, handoff_ratio: float,
                       tail: int = 6, tail_shape="ew_births"):
    """`runin_census` as the population's `target_sizes` (`population.SizeTrajectory`)."""
    from ..population.size import SizeTrajectory

    return SizeTrajectory.from_table(runin_census(curve, runin, n_per_generation=n_per_generation,
                                                  handoff_ratio=handoff_ratio, tail=tail,
                                                  tail_shape=tail_shape))


def is_named(model: str | None) -> bool:
    """True when ``model`` names a history of the package (``name@k``), not a stdpopsim model."""
    return isinstance(model, str) and "@" in model


def history(name: str) -> History:
    """The named history ``name`` (``"uk_fitted@1"``)."""
    try:
        return HISTORIES[name]
    except KeyError:
        raise ValueError(f"unknown history {name!r}; the package's histories: "
                         f"{', '.join(sorted(HISTORIES))}") from None


# -- the run-in time offset ---------------------------------------------------------------------

def _size_at(ep, t: float) -> float:
    """Size of demes epoch ``ep`` at time ``t`` inside it."""
    if ep.start_size == ep.end_size or math.isinf(ep.start_time):
        return float(ep.end_size)
    x = (ep.start_time - t) / (ep.start_time - ep.end_time)
    if ep.size_function == "linear":
        return float(ep.start_size + (ep.end_size - ep.start_size) * x)
    return float(ep.start_size * (ep.end_size / ep.start_size) ** x)


def shift_graph(graph, runin: float):
    """A demes graph (`demes.Graph` or its dict) seen from the hand-off, ``runin`` generations
    before its time 0 (a graph in other time units is first converted to generations): every
    time less ``runin``; what lies wholly below the hand-off (demes,
    epochs, migrations and pulses that end at or before it) is dropped, and an epoch or migration
    spanning it is cut there (an epoch's size at the cut from its size function). Returns a
    resolved `demes.Graph`."""
    import demes

    g = graph if isinstance(graph, demes.Graph) else demes.Builder.fromdict(dict(graph)).resolve()
    if g.time_units != "generations":
        # ``runin`` is in generations: shift a graph in other units (years) in generations
        # (audit batch 5, #22)
        g = g.in_generations()
    R = float(runin)
    if R == 0:
        return g
    if R < 0:
        raise ValueError(f"runin must be >= 0, got {runin}")
    b = demes.Builder(time_units=g.time_units, generation_time=g.generation_time,
                      description=g.description)
    kept = set()
    for d in g.demes:
        if not d.start_time > R:
            continue
        epochs = []
        for ep in d.epochs:
            if not ep.start_time > R:
                continue
            if ep.end_time >= R:
                epochs.append({"end_time": ep.end_time - R, "start_size": ep.start_size,
                               "end_size": ep.end_size, "size_function": ep.size_function,
                               "selfing_rate": ep.selfing_rate, "cloning_rate": ep.cloning_rate})
            else:
                epochs.append({"end_time": 0.0, "start_size": ep.start_size,
                               "end_size": _size_at(ep, R), "size_function": ep.size_function,
                               "selfing_rate": ep.selfing_rate, "cloning_rate": ep.cloning_rate})
        for e in epochs:
            if e["start_size"] == e["end_size"]:
                e["size_function"] = "constant"
        kw: dict[str, Any] = {"epochs": epochs, "description": d.description}
        if d.ancestors:
            kw.update(ancestors=list(d.ancestors), proportions=list(d.proportions),
                      start_time=d.start_time - R)
        elif not math.isinf(d.start_time):
            kw["start_time"] = d.start_time - R
        b.add_deme(d.name, **kw)
        kept.add(d.name)
    for m in g.migrations:
        if m.start_time > R and m.source in kept and m.dest in kept:
            b.add_migration(source=m.source, dest=m.dest, rate=m.rate,
                            start_time=m.start_time - R, end_time=max(m.end_time - R, 0.0))
    for p in g.pulses:
        if p.time > R:
            b.add_pulse(sources=list(p.sources), dest=p.dest, proportions=list(p.proportions),
                        time=p.time - R)
    return b.resolve()


# -- the DTWF window ----------------------------------------------------------------------------

def last_steep_change(demography, demes_sampled) -> float:
    """Generations above the hand-off of the last steep size change (`STEEP_RATE`) of the
    sampled demes of an msprime.Demography in hand-off time; 0 when there is none."""
    dbg = demography.debug()
    ids = [demography[name].id for name in demes_sampled]
    last = 0.0
    prev = None
    for ep in dbg.epochs:
        for i in ids:
            p = ep.populations[i]
            if prev is not None and ep.start_time > 0:
                a, b = prev[i], float(p.start_size)
                if a > 0 and b > 0 and abs(math.log(b / a)) >= STEEP_RATE * ep.start_time:
                    last = max(last, float(ep.start_time))
            if (abs(float(p.growth_rate)) >= STEEP_RATE and math.isfinite(ep.end_time)
                    and p.start_size != p.end_size):
                last = max(last, float(ep.end_time))
        prev = {i: float(ep.populations[i].end_size) for i in ids}
    return last


def adaptive_dtwf_window(demography, samples: dict[str, int], *,
                         threshold: float = ADAPTIVE_DTWF_THRESHOLD,
                         min_window: float = 10.0, max_window: float = 200.0) -> float:
    """Smallest generation ``t`` in ``[min_window, max_window]`` at which the expected DTWF
    surviving-lineage density ``k_t / (2 N_t) < threshold`` across every deme holding lineages.

    Tracks the exact discrete-time Wright-Fisher expected lineage count
    ``k_{t+1} = 2 N_t (1 - (1 - 1 / (2 N_t))^{k_t})`` along ``demography``'s population-size
    trajectory, starting from the sampled demes. When a deme starts (forward in time) inside the
    window, its lineages move to its ancestors at that time (`_lineage_moves`: splits, admixtures,
    mass migrations), so multi-deme histories whose demes split inside the window are handled.
    Continuous migration is not tracked.
    """
    import numpy as np

    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}")
    t_max = max(1, int(math.ceil(max_window)))
    t_min = max(1, int(math.ceil(min_window)))
    dbg = demography.debug()
    steps = np.arange(0, t_max + 1, dtype=np.float64)
    traj = dbg.population_size_trajectory(steps)
    k: dict[int, float] = {}
    for name, n in samples.items():
        pid = demography[name].id
        k[pid] = k.get(pid, 0.0) + 2.0 * float(n)
    moves = sorted(_lineage_moves(demography), key=lambda mv: mv[0])
    j = 0
    for t in range(t_max + 1):
        # a deme that starts (forward in time) at or before t hands its lineages to its
        # ancestors (splits, admixtures, mass migrations), in time order
        while j < len(moves) and moves[j][0] <= t:
            _, src, dests = moves[j]
            j += 1
            moved = k.get(src, 0.0)
            if moved <= 0.0:
                continue
            frac = sum(f for _, f in dests)
            k[src] = moved * (1.0 - frac)
            for dest, f in dests:
                k[dest] = k.get(dest, 0.0) + moved * f
        max_ratio = 0.0
        for pid, kp in k.items():
            if kp <= 0.0:
                continue
            two_n = 2.0 * float(traj[t, pid])
            if two_n <= 0.0:
                raise ValueError(f"adaptive dtwf_window: deme {demography.populations[pid].name!r} "
                                 f"holds lineages at generation {t} but has no size there")
            max_ratio = max(max_ratio, kp / max(two_n, 1.0))
        if t >= t_min and max_ratio < threshold:
            return float(t)
        for pid, kp in k.items():
            if kp <= 0.0:
                continue
            two_n = max(2.0 * float(traj[t, pid]), 1.0)
            k[pid] = two_n * (-math.expm1(kp * math.log1p(-1.0 / two_n))) if two_n > 1.0 \
                else min(kp, 1.0)
    return float(max_window)


def _lineage_moves(demography) -> list[tuple[float, int, list[tuple[int, float]]]]:
    """``(time, source id, [(dest id, fraction), ...])`` for every event of ``demography`` that
    moves lineages between demes in one step backward in time: a population split (all of a
    derived deme's lineages to the ancestor), an admixture (to the ancestors in proportion) and
    a mass migration (``proportion`` of the source's lineages to the destination)."""
    import msprime

    def pid(x):
        return demography[x].id

    out = []
    for ev in demography.events:
        if isinstance(ev, msprime.demography.PopulationSplit):
            for d in ev.derived:
                out.append((float(ev.time), pid(d), [(pid(ev.ancestral), 1.0)]))
        elif isinstance(ev, msprime.demography.Admixture):
            out.append((float(ev.time), pid(ev.derived),
                        [(pid(a), float(p)) for a, p in zip(ev.ancestral, ev.proportions)]))
        elif isinstance(ev, msprime.demography.MassMigration):
            out.append((float(ev.time), pid(ev.source),
                        [(pid(ev.dest), float(ev.proportion))]))
    return out


def dtwf_window(demography, demes_sampled, *, mode: str = "auto",
                samples: dict[str, int] | None = None,
                threshold: float = ADAPTIVE_DTWF_THRESHOLD) -> float:
    """The DTWF window (generations above the hand-off):

    * ``mode="auto"`` (default): D-0152's rule — past the last steep size change of the sampled
      demes (`last_steep_change`), rounded up to the next multiple of `DTWF_STEP` (200 for
      ``uk_fitted@1`` with a 50-generation run-in).
    * ``mode="short"``: `DEFAULT_SHORT_DTWF_WINDOW` (30 generations).
    * ``mode="adaptive"``: `adaptive_dtwf_window` stopping when ``k_t / (2 N_t) < threshold``.
    """
    if mode == "short":
        return float(DEFAULT_SHORT_DTWF_WINDOW)
    if mode == "adaptive":
        if samples is None:
            raise ValueError("adaptive dtwf_window requires samples={deme: n}")
        return adaptive_dtwf_window(demography, samples, threshold=threshold)
    if mode != "auto":
        raise ValueError(f"unknown dtwf_window mode {mode!r}; one of 'auto', 'short', 'adaptive'")
    t = last_steep_change(demography, demes_sampled)
    return (math.floor(t / DTWF_STEP) + 1) * DTWF_STEP
