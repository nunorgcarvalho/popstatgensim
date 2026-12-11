"""The realistic founder model (D-0134): linkage disequilibrium and a real array's spectrum.

`realistic(base)` turns a frequency model (an `Independent` or `Structured`, or a number of
founders) into `Copying` founders over the same model whose root frequencies follow the UK
Biobank array's spectrum (``afs=("spectrum", "ukb_array")``, `founders.spectra`), with the panel
size and switch rate of `REALISTIC`.

How the parameters were chosen (``validation/array_spectrum.py``; aggregates of the UK Biobank
array as phased by Loh et al., HapMap II genetic map; numbers in
``docs/architecture/ukb_like_cohort.md``, Founders). `Copying`'s expected r^2 between two sites
``d`` Morgans apart is ``exp(-2 rho d) / (P - 1)``, and its mean LD Score at ``delta`` sites per
Morgan in a window of ``W`` is ``1 + delta (1 - exp(-2 rho W)) / (rho (P - 1))``. Two
aggregates of the real array (sites with MAF >= 1%, 5,000 people, chromosomes 2, 8, 15 and 22)
fix the two parameters:

* the mean r^2 of pairs of sites closer than ``R2_NEAR_CM`` gives the level, ``P = 1 + 1/r^2``
  rounded to an integer;
* the mean LD Score in a 1 cM window, at the array's density of sites with MAF >= 1%, gives
  the switch rate at that ``P`` (so the model carries the array's total LD, which is what LD
  Score methods see; its decay is a single exponential, faster in its tail and slower at the
  shortest distances than the real one).

Copied sites have the panels' frequencies, multiples of ``1/P``, so alleles rarer than about
``1/(2P)`` would mostly be lost. The rare-variant overlay (D-0135, ``overlay_maf="auto"``) draws
sites with a root MAF below ``1/(2P)`` independently instead, at the spectrum's frequencies and
without LD. ``p0`` stays the model's root frequency (D-0099, D-0101). The overlay is a shortcut:
ideally rare variants would sit on realistic haplotypes, which needs a genealogy.

Changing `REALISTIC` changes the output of every profile that uses ``founders: realistic``:
bump the behavior version of those families (``profiles``) when doing so.
"""

from __future__ import annotations

from .base import FounderSpec, _FrequencyModel
from .copying import Copying
from .structured import Independent

__all__ = ["REALISTIC", "realistic"]

#: The realistic founder model: spectrum name, panel size and switches per Morgan.
REALISTIC: dict = {"spectrum": "ukb_array", "panel_size": 13, "switches_per_morgan": 417.0,
                   "overlay_maf": "auto"}


def realistic(base: FounderSpec | int) -> Copying:
    """`Copying` founders over ``base`` (a frequency model, or ``n`` for ``Independent(n)``)
    with the array's spectrum as the root frequencies and `REALISTIC`'s panel and switch rate."""
    if isinstance(base, int) and not isinstance(base, bool):
        base = Independent(n=base)
    if not isinstance(base, _FrequencyModel):
        raise ValueError("realistic founders need a frequency model (Independent or Structured) "
                         f"or a number of founders, got {type(base).__name__}")
    base = base.replace(afs=("spectrum", REALISTIC["spectrum"]))
    return Copying(base=base, panel_size=int(REALISTIC["panel_size"]),
                   switches_per_morgan=float(REALISTIC["switches_per_morgan"]),
                   overlay_maf=REALISTIC["overlay_maf"])
