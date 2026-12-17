"""The ``founders`` parameter of population families (D-0134).

``founders: independent`` (the generic profiles' default) keeps sites in linkage equilibrium at
the base model's frequencies (``("uniform", 0.05, 0.95)`` unless the family sets another);
``founders: realistic`` uses `founders.realistic`: `Copying` (linkage disequilibrium) over the
same base with the UK Biobank array's allele frequency spectrum. A profile with realistic
founders names the spectrum as a dataset, so its digest covers the spectrum's content.

``founders: coalescent`` takes the founders from the long time scale (`founders.Coalescent`,
D-0141 to D-0151): the family's ``coalescent`` parameter holds its keywords, plus ``deme`` (the
sampled deme of the history; default ``"pop"``, the one deme of a history without a model) and
``handoff_ratio`` (the hand-off size as a multiple of the founders' number, for D-0142's
effective size; default: the ``handoff_size`` given, else the founders' number). The founders
are the whole population at the hand-off: one generation's size. The genome slot is then a
site selection (``{kind: sites, select: ...}``): the founders supply the map.
What the parameter leaves out is filled by the profile version at build (`profiles.base`,
D-0152): the family's default history, the run-in and the version's measured ``handoff_ratio``.
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["FOUNDER_MODELS", "founder_spec", "founder_refs", "coalescent_spec", "check_genome_slot"]

#: Values of a family's ``founders`` field.
FOUNDER_MODELS = ("independent", "realistic", "coalescent")


def coalescent_spec(n: int, coalescent: Mapping[str, Any] | None) -> dict:
    """The `founders.Coalescent` dict for ``n`` founders from a family's ``coalescent``
    parameter (see the module notes)."""
    from ...founders import Coalescent

    from ...founders import histories

    kw = dict(coalescent or {})
    deme = str(kw.pop("deme", "pop"))
    ratio = kw.pop("handoff_ratio", None)
    if histories.is_named(kw.get("model")) and histories.history(kw["model"]).handoff == "curve":
        ratio = None            # a curve history sets the hand-off size itself (D-0169)
    if "dtwf_window" in kw:
        w = kw.pop("dtwf_window")
        if "recent_model" in kw and kw["recent_model"] is not None:
            raise ValueError("give coalescent dtwf_window or recent_model, not both")
        if w is None or (not isinstance(w, str) and float(w) == 0.0):
            kw["recent_model"] = None
        else:
            kw["recent_model"] = ("dtwf", w)
    if ratio is not None:
        if "handoff_size" in kw and kw["handoff_size"] is not None:
            raise ValueError("give coalescent handoff_ratio or handoff_size, not both")
        kw["handoff_size"] = float(ratio) * int(n)
    return Coalescent(samples={deme: int(n)}, **kw).to_dict()


def founder_spec(founders: str, base, coalescent: Mapping[str, Any] | None = None) -> dict:
    """The founders' spec (a dict) for ``founders`` over ``base`` (a frequency model spec, or a
    number of founders for an `Independent`; for ``"coalescent"`` the number of founders, with
    ``coalescent`` the family's parameter)."""
    from ...founders import realistic

    if founders == "coalescent":
        if not isinstance(base, int):
            raise ValueError("coalescent founders need a number of founders")
        return coalescent_spec(base, coalescent)
    if coalescent is not None:
        raise ValueError("the coalescent parameter is for founders: coalescent")
    if founders == "realistic":
        return realistic(base).to_dict()
    if founders != "independent":
        raise ValueError(f"founders must be one of {FOUNDER_MODELS}, got {founders!r}")
    if isinstance(base, int):
        return {"kind": "independent", "n": int(base)}    # as written before D-0134
    return base.to_dict()


def founder_refs(values: Mapping[str, Any]) -> dict[str, Any]:
    """The dataset named by a ``founders`` value: the spectrum of the realistic model."""
    from ...founders import REALISTIC

    return {"founders": REALISTIC["spectrum"]} if values.get("founders") == "realistic" else {}


def check_genome_slot(founders: str, genome) -> None:
    """A genome slot fits the founders: a site selection exactly when they supply the map."""
    kind = None if genome is None else (genome.get("kind") if isinstance(genome, Mapping)
                                        else getattr(genome, "kind", None))
    if founders == "coalescent" and kind != "sites":
        raise ValueError("founders: coalescent supply the map; give the genome slot as a site "
                         "selection, e.g. genome={'kind': 'sites', 'select': 'array'}")
    if founders != "coalescent" and kind == "sites":
        raise ValueError("a 'sites' genome slot needs founders that supply the map "
                         "(founders: coalescent)")
