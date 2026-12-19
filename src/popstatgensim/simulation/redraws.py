"""Building generations from given records instead of from a mating model.

Two things share this machinery (inventory gaps G11 and G15):

* `add_designed_generations` appends the generations of a designed pedigree
  (`simulation.designed`) to a population that holds only its founders, drawing the
  transmissions from the usual ``("meiosis", g)`` streams;
* `redraw_founders` rebuilds a population that already ran with new founder alleles while the
  pedigree, the unions, the offspring attributes and every transmission record (and de novo
  mutation) stay as they were.

`Population.from_pedigree` and `Population.redraw_founders` are the public entry points.
"""

from __future__ import annotations

import copy

import numpy as np

from ..core.errors import SpecError
from ..genome.mutation import rate_is_zero
from ..genome.store import genome_resolution
from ..genome.transmission import KeyedTransmission
from ..mating.context import MatingResult
from ..mating.model import as_mating
from ..population.structure import Structure
from ..traits.architecture import Architecture

__all__ = ["add_designed_generations", "redraw_founders"]


def add_designed_generations(pop, ped) -> None:
    """Append the generations 1.. of ``ped`` (a `DesignedPedigree`) to ``pop`` (generation 0 only)."""
    if pop.n_generations != 1:
        raise ValueError("a designed pedigree is added to a population that has only its founders")
    if pop.n_latest != ped.n_founders:
        raise SpecError(f"the pedigree has {ped.n_founders} founders but the population has "
                        f"{pop.n_latest}")
    ind = pop.individuals
    for g in range(1, ped.n_generations):
        rows = ped.rows(g)
        mother, father = ped.mother[rows], ped.father[rows]
        pairs: dict[tuple[int, int], int] = {}
        union = np.empty(mother.size, np.int64)
        for k, (m, f) in enumerate(zip(mother.tolist(), father.tolist())):
            union[k] = pairs.setdefault((m, f), len(pairs))
        n_off = np.bincount(union, minlength=len(pairs))
        for m, f in ped.matings.tolist():                      # childless matings, this generation
            if 1 + max(int(ped.generation[m]), int(ped.generation[f])) == g and (m, f) not in pairs:
                pairs[(m, f)] = len(pairs)
                n_off = np.append(n_off, 0)
        um = np.array([p[0] for p in pairs], np.int64)
        uf = np.array([p[1] for p in pairs], np.int64)
        res = MatingResult(
            generation=g, union_mother=um, union_father=uf,
            union_round=np.zeros(um.size, np.int32), union_deme=np.full(um.size, -1, np.int32),
            union_n_offspring=n_off.astype(np.int32), mother=mother, father=father, union=union,
            sex=ped.sex[rows], deme=np.asarray(ind.deme)[mother].astype(np.int32),
            diagnostics={"designed": True})
        pop.genome.add_generation(res.mother, res.father, pop.streams.get("meiosis", g),
                                  mutations=pop._draw_mutations(g, 2 * len(mother)))
        new = res.append_to(ind, pop.unions)
        coords = pop._coords[-1]
        pop._coords.append(coords)
        pop._offspring_attrs(g, new, res, coords)
        pop._eval_or_defer(g, eager=pop._needs_eager_traits())
        pop.log.append({"generation": g, "n": int(new.stop - new.start), "structure": None,
                        "deme_map": None, "migration": None, "mating": res.diagnostics,
                        "traits": pop.architecture.diagnostics.get(g, {}), "recorders": {},
                        "timing": {}})


def _reads_traits(pop) -> bool:
    ms = [pop._initial["mating"]] + [p["mating"] for p in pop.schedule if p.get("mating")]
    return any(m.get("assortment") is not None for m in ms)


def redraw_founders(old, key: int | None = None, *, draw: int | None = None):
    """A population with ``old``'s pedigree, unions and transmissions and new founder alleles.

    See `Population.redraw_founders`."""
    from .population import Population

    if (key is None) == (draw is None):
        raise ValueError("redraw_founders takes the founders' stream key or the study's draw "
                         "index (draw=), one of the two")
    if draw is not None:
        from ..study.spec import combine_draw

        if isinstance(draw, bool) or int(draw) != draw or draw < 0:
            raise ValueError(f"draw must be an int >= 0, got {draw!r}")
        key = combine_draw(old._initial.get("founder_draw"), int(draw))
    elif isinstance(key, bool) or int(key) != key or key < 0:
        raise ValueError(f"key must be an int >= 0, got {key!r}")
    key = None if key is None else int(key)
    if old.founder_spec is None:
        raise SpecError("redraw_founders: the founders were given as arrays, not as a "
                        "FounderSpec, so there is no generator to draw again")
    ind0 = old.individuals
    init = old._initial
    n0 = int(ind0.generation_sizes[0])
    supplies = bool(getattr(old.founder_spec, "supplies_map", False))
    if supplies and not rate_is_zero(old.mutation_rate):
        raise SpecError("redraw_founders: founders that supply their map (a tree sequence) give "
                        "the redraw other sites, so de novo mutations (kept by site) cannot carry "
                        "over; redraw a population without mutation")
    new = Population(
        genome=old._genome_slot if supplies else old.map, founders=old.founder_spec,
        traits=Architecture.from_dict(init["traits"]),
        mating=as_mating(init["mating"], record=True),
        structure=None if init["structure"] is None else Structure.from_dict(init["structure"]),
        seed=old.seed, storage=old.storage, storage_options=old.storage_options or None,
        deme_map=init["deme_map"], keep_genotypes=old.keep_genotypes,
        founder_sex=np.asarray(ind0.sex[:n0]), founder_draw=key,
        mutation_rate=old.mutation_rate)
    if not np.array_equal(new.individuals.deme, ind0.deme[:n0]):
        raise SpecError("redraw_founders: the new founders have different demes than the old "
                        "ones, so the transmissions do not fit them")
    if supplies:
        # another realization has other sites; the records carry over on the same tick axis
        same_axis = (np.array_equal(new.map.chrom_ticks, old.map.chrom_ticks)
                     and new.map.ticks_per_morgan == old.map.ticks_per_morgan
                     and new.map.interference_nu == old.map.interference_nu)
        if not same_axis:
            raise SpecError("redraw_founders: the new founders' map has other chromosome lengths "
                            "than the old one, so the transmissions do not carry over")
        if old.n_generations > 1 and genome_resolution(old.genome) == "site" \
                and not isinstance(getattr(old.genome, "_records", [None, None])[1],
                                   KeyedTransmission):
            raise SpecError("redraw_founders: the population's records are at site resolution, "
                            "tied to its sites; founders that supply their map need tick "
                            "resolution or keyed crossovers to be redrawn")
    attrs = ind0.attrs
    for g in range(1, old.n_generations):
        rows = ind0.generation_slice(g)
        try:
            t = getattr(old.genome, "_records", [None] * (g + 1))[g]
            if not isinstance(t, KeyedTransmission):   # keyed: the same records, undrawn
                t = old.genome.transmission(g)
            elif supplies:
                t = KeyedTransmission(new.map, t.key, t.n_gametes, t.source, t.site)
        except ValueError as e:
            raise SpecError(f"redraw_founders: {e}; build the population with "
                            "keep_genotypes='all' to keep every transmission record") from None
        mother, father = np.asarray(ind0.mother[rows]), np.asarray(ind0.father[rows])
        new.genome.add_generation(mother, father, new.streams.get("meiosis", g), transmission=t,
                                  mutations=old.genome.mutations(g))
        sel = np.flatnonzero(np.asarray(old.unions.generation) == g)
        new.unions.append(mother=old.unions.mother[sel], father=old.unions.father[sel],
                          generation=g, n_offspring=old.unions.n_offspring[sel],
                          round=old.unions.round[sel])
        new.individuals.append(sex=ind0.sex[rows], mother=mother, father=father,
                               union=ind0.union[rows], deme=ind0.deme[rows],
                               attrs={k: np.asarray(v)[rows] for k, v in attrs.items()})
        new._coords.append(old._coords[g])
        new._eval_or_defer(g, eager=new._needs_eager_traits())
    if "role" in attrs:                       # the founders' roles (a new column starts at -1)
        new.individuals.add_attr("role", np.asarray(attrs["role"])[:n0], generation=0)
    if getattr(old, "birth_years", None) is not None:   # years drawn during the run
        from ..population.ages import BIRTH_YEAR_ATTR

        new.individuals.add_attr(BIRTH_YEAR_ATTR, np.asarray(attrs[BIRTH_YEAR_ATTR])[:n0],
                                 generation=0)
        new.birth_years = old.birth_years
    elif "birth_year" in attrs:              # founders' years drawn by a yearly mating model
        new.individuals.add_attr("birth_year", np.asarray(attrs["birth_year"])[:n0], generation=0)
    new.mate_history = getattr(old, "mate_history", None)
    new.target_sizes = getattr(old, "target_sizes", None)
    new.schedule = copy.deepcopy(old.schedule)
    new.mating, new.structure = old.mating, old.structure
    new._numbering, new._deme_names = old._numbering, old._deme_names
    new._pending_map = old._pending_map
    new._initial = {**copy.deepcopy(init), "founder_draw": key}
    if _reads_traits(old):
        new._initial["not_describable"] = (
            "mating reads trait values, so re-running the spec with the new founder draw would "
            "make a different pedigree from the one kept here")
    new.log = [new.log[0]] + [{**e, "traits": new.architecture.diagnostics.get(g, {})}
                              for g, e in enumerate(copy.deepcopy(old.log)) if g >= 1]
    for a in old.added_traits:
        from ..study.spec import AddedTrait

        at = AddedTrait.from_dict(a)
        new.add_trait(at.trait.name, *at.trait.components, link=at.trait.link,
                      correlate=[(c.a, c.b, c.r) for c in at.correlations], draw_key=at.draw_key)
    new.added_traits = [dict(a) for a in old.added_traits]
    return new
