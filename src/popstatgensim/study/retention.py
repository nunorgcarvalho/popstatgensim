"""What a dense population has to keep, resolved from what a study asks of it (design 2.3, 3.6).

A dense store keeps the genotypes of the latest ``keep_genotypes`` generations only. `complete`
resolves ``population.keep_genotypes`` from the study: no request may meet a generation whose
genotypes were dropped, and a ``redraw`` the study declares must be possible. The needs are

* **the measurements**: a request that reads genomes (`quantities.reads`: genotypes, haplotypes,
  transmission records, origins) needs the generations it is evaluated at, and the earlier ones it reads too (their parents'
  generation, or the older members of anchored pairs: `quantities.reads` ``back``); a record (GRM, summary statistics, ...) or a bundle export needs the
  generations of its cohort;
* **``redraw: [traits]``**: the traits that leave the population node are computed afterwards
  from the stored alleles, at the generations where they are measured (a request that reads trait
  values or effects, or a record): so the genotypes of those generations, plus the previous
  generation for a trait with a component that reads the parents' genotypes
  (``Tags.reads`` has ``parental_genotype``: ``ParentalGenetic``), plus every earlier generation
  for one that reads the parents' values (``parental_value``: ``Transmission``). A trait inherits
  what the moved traits it refers to need. A founder redraw keeps nothing: it simulates again
  with the founders' stream keyed.

The store can only keep the *latest* ``k`` generations, so the need is the number of generations
from the earliest needed one to the last. A dense store always keeps at least two (the
parents of the next generation; ``null``, which a population built by hand also has, stays when
nothing more is needed), and ``"all"`` stands for ``k >= n_generations``. Mosaic stores
keep every transmission record: nothing is resolved for them.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from ..core.errors import SpecError
from ..traits.architecture import Trait
from ..traits.components import parse_ref
from .spec import n_generations

__all__ = ["needed_generations", "resolve_keep", "trait_flags"]

#: The latest generations a dense store keeps whatever is asked: the parents of the next one.
_FLOOR = 2


def trait_flags(traits: Iterable[Trait]) -> dict[str, tuple[bool, bool]]:
    """For each trait, ``(reads the parents' genotypes, reads the parents' values)``, itself or
    through a trait among ``traits`` that it refers to."""
    traits = list(traits)
    own: dict[str, list[bool]] = {}
    deps: dict[str, set[str]] = {}
    for t in traits:
        reads = set().union(*(c.tags().reads for c in t.components)) if t.components else set()
        own[t.name] = [("parental_genotype" in reads), ("parental_value" in reads)]
        deps[t.name] = {parse_ref(r)[0] for c in t.components for r, _ in c.references()} - {t.name}
    changed = True
    while changed:
        changed = False
        for n, ds in deps.items():
            for d in ds & set(own):
                for i in (0, 1):
                    if own[d][i] and not own[n][i]:
                        own[n][i] = True
                        changed = True
    return {n: (a, b) for n, (a, b) in own.items()}


def _cohort_generations(name: str, cohorts: Mapping, n_gen: int) -> set[int]:
    c = cohorts[name]
    if c.get("generations") is not None:
        out = {g + n_gen if g < 0 else g for g in c["generations"]}
        if c.get("from") is not None:
            out &= _cohort_generations(c["from"], cohorts, n_gen)
    elif c.get("from") is not None:
        out = _cohort_generations(c["from"], cohorts, n_gen)
    else:
        out = set(range(n_gen))
    out = {g for g in out if 0 <= g < n_gen}
    if c.get("with_parents"):
        out |= {g - 1 for g in out if g > 0}
    return out


def _measured(m: Mapping, cohorts: Mapping, n_gen: int) -> set[int]:
    on = m.get("on") or {}
    if "cohort" in on:
        return _cohort_generations(on["cohort"], cohorts, n_gen) if on["cohort"] in cohorts else set()
    g = on.get("generation", "each")
    gs = range(n_gen) if g == "each" else (g if isinstance(g, (list, tuple)) else [g])
    return {x + n_gen if x < 0 else x for x in gs if -n_gen <= x < n_gen}


def needed_generations(study: Mapping, redrawn: Iterable[Trait] = ()) -> dict[str, Any]:
    """The generations whose genotypes the study needs, and why.

    ``study`` has ``population``, ``cohorts``, ``records``, ``exports`` and ``measurements`` (complete or not,
    with canonical quantities); ``redrawn`` are the traits that will be computed after the run
    (those the ``traits`` node adds, when the study redraws traits). Returns ``{"generations":
    sorted list, "measured": sorted list of the generations where trait values are read}``.
    """
    from ..quantities import reads

    n_gen = n_generations(study["population"])
    cohorts = study.get("cohorts") or {}
    need: set[int] = set()
    measured: set[int] = set()
    for m in study.get("measurements") or ():
        try:
            r = reads(m)
        except (ValueError, TypeError, KeyError):
            continue                       # `complete` reports an invalid request elsewhere
        gens = _measured(m, cohorts, n_gen)
        if r["genomes"]:
            need |= gens | {g - k for g in gens for k in range(1, r["back"] + 1) if g - k >= 0}
            if r["since"] is not None and gens:
                need |= set(range(r["since"], max(gens) + 1))
        if r["traits"]:
            measured |= gens
    for rec in (study.get("records") or {}).values():
        c = (rec.get("on") or {}).get("cohort")
        if c in cohorts:
            gens = _cohort_generations(c, cohorts, n_gen)
            need |= gens
            measured |= gens
    for e in study.get("exports") or ():
        c = e.get("cohort") if isinstance(e, Mapping) else None
        if c in cohorts:                   # a bundle holds the genotypes and the phenotypes
            gens = _cohort_generations(c, cohorts, n_gen)
            need |= gens
            measured |= gens
    redrawn = list(redrawn)
    if redrawn and measured:
        flags = trait_flags(redrawn)
        need |= measured
        if any(a for a, _ in flags.values()):
            need |= {g - 1 for g in measured if g > 0}
        if any(b for _, b in flags.values()):
            need |= set(range(max(measured) + 1))
    return {"generations": sorted(need), "measured": sorted(measured)}


def _count(k) -> int | None:
    return None if k is None else (10 ** 9 if k == "all" else int(k))


def resolve_keep(population: dict, study: Mapping, redrawn: Iterable[Trait] = (), *,
                 completed: bool = False) -> dict:
    """``population`` (complete) with ``keep_genotypes`` resolved from the study's needs; a new dict.

    A sheet's own ``keep_genotypes`` (or ``storage_options.keep_last``) may ask for more than the
    needs and is an error when it asks for less. A spec that was completed before (``completed``)
    cannot tell its resolved value from a sheet's, so a smaller value is raised to the needs
    (completing again with more measurements is what the checks engine does). Mosaic stores are
    returned unchanged.
    """
    if population.get("storage") != "dense":
        return population
    n_gen = n_generations(population)
    info = needed_generations({**study, "population": population}, redrawn)
    gens = info["generations"]
    need = n_gen - min(gens) if gens else 0
    opts = population.get("storage_options") or {}
    in_options = "keep_last" in opts and population.get("keep_genotypes") is None
    given = opts["keep_last"] if in_options else population.get("keep_genotypes")
    if given is None and in_options:
        given = "all"                       # keep_last: null keeps everything
    k = _count(given)
    if k is not None and k < need and not completed:
        where = "storage_options.keep_last" if in_options else "population.keep_genotypes"
        raise SpecError(
            f"{where} = {given!r} keeps the latest {k} generations, but the study needs the "
            f"genotypes of generations {gens} of {n_gen} ({_why(info, redrawn)}), which is the latest "
            f"{need}: ask for at least {need}, or 'all', or leave keep_genotypes out and it is "
            "resolved from the study")
    resolved = max(need, _FLOOR, k or 0)
    out = dict(population)
    if in_options:
        return out                          # the sheet fixed the store option itself
    if given is None and resolved <= _FLOOR:
        return out                          # null is the dense default, the latest two
    out["keep_genotypes"] = "all" if resolved >= n_gen else resolved
    return out


def _why(info: Mapping, redrawn: Iterable[Trait]) -> str:
    names = [t.name for t in redrawn]
    return ("measurements" + (f" and the redraw of the effects of {', '.join(names)}" if names else ""))
