"""The ``founders`` parameter of population families (D-0134).

``founders: independent`` (the generic profiles' default) keeps sites in linkage equilibrium at
the base model's frequencies (``("uniform", 0.05, 0.95)`` unless the family sets another);
``founders: realistic`` uses `founders.realistic`: `Copying` (linkage disequilibrium) over the
same base with the UK Biobank array's allele frequency spectrum. A profile with realistic
founders names the spectrum as a dataset, so its digest covers the spectrum's content.
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["FOUNDER_MODELS", "founder_spec", "founder_refs"]

#: Values of a family's ``founders`` field.
FOUNDER_MODELS = ("independent", "realistic")


def founder_spec(founders: str, base) -> dict:
    """The founders' spec (a dict) for ``founders`` over ``base`` (a frequency model spec, or a
    number of founders for an `Independent`)."""
    from ...founders import realistic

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
