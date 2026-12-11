"""Named data a profile refers to (a density grid, a table of assessment centers).

A profile names data by a string; its digest includes the data's own sha256, so a profile's
identity changes when its data change even though its text does not. Data come from two places:

* the population grids shipped with `population.maps` (``POPULATION_GRIDS``, e.g.
  ``"gb_1975_20km"``), with the sha256 their registry entry records;
* the allele frequency spectra shipped with `founders.spectra` (``ALLELE_SPECTRA``, e.g.
  ``"ukb_array"``), likewise;
* a registry root's ``arrays/`` directory: ``<name>.npz`` and a sidecar ``<name>.yaml`` with
  ``sha256`` (of the ``.npz`` file's bytes) and ``provenance`` (source, license, year,
  derivation). `Dataset.load` checks the file against the sha256.

A family says which of its fields name data (`Family.data_fields`).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any

from .refs import ProfileError

__all__ = ["Dataset", "file_sha256", "allele_spectra", "population_grids"]


def file_sha256(path) -> str:
    """Hexadecimal sha256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Dataset:
    """One named dataset: its ``name``, ``sha256``, ``provenance`` and where it comes from
    (``path`` of an ``.npz`` file, or ``source`` ``"population_grid"`` or
    ``"allele_spectrum"``)."""

    name: str
    sha256: str
    provenance: dict = field(default_factory=dict)
    path: str | None = None
    source: str = "arrays"

    def load(self) -> Any:
        """The data: a `population.maps.PopulationGrid` for a grid, a
        `founders.spectra.AlleleSpectrum` for a spectrum, else the ``.npz`` arrays as a dict
        (after checking the file's sha256)."""
        if self.source == "population_grid":
            from ..population.maps import population_grid

            return population_grid(self.name)
        if self.source == "allele_spectrum":
            from ..founders.spectra import allele_spectrum

            return allele_spectrum(self.name)
        got = file_sha256(self.path)
        if got != self.sha256:
            raise ProfileError(f"dataset {self.name!r}: {self.path} has sha256 {got[:12]}..., "
                               f"its record says {self.sha256[:12]}...; the file was changed")
        import numpy as np

        with np.load(self.path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def read_arrays_dir(path: str, loader) -> dict[str, Dataset]:
    """The datasets of a registry root's ``arrays/`` directory (``<name>.yaml`` sidecars)."""
    import yaml

    out: dict[str, Dataset] = {}
    if not os.path.isdir(path):
        return out
    for fn in sorted(os.listdir(path)):
        if not fn.endswith(".yaml"):
            continue
        name = fn[:-5]
        with open(os.path.join(path, fn)) as f:
            meta = yaml.load(f, Loader=loader) or {}
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str):
            raise ProfileError(f"{os.path.join(path, fn)}: a dataset sidecar needs 'sha256'")
        data = os.path.join(path, meta.get("file", name + ".npz"))
        if not os.path.isfile(data):
            raise ProfileError(f"{os.path.join(path, fn)}: data file {data} is missing")
        out[name] = Dataset(name=name, sha256=meta["sha256"],
                            provenance=dict(meta.get("provenance") or {}), path=data)
    return out


def population_grids() -> dict[str, Dataset]:
    """The population grids of `population.maps` as datasets."""
    from ..population.maps import POPULATION_GRIDS

    return {name: Dataset(name=name, sha256=e["sha256"], source="population_grid",
                          provenance={k: v for k, v in e.items() if k not in ("file", "sha256")})
            for name, e in POPULATION_GRIDS.items()}


def allele_spectra() -> dict[str, Dataset]:
    """The allele frequency spectra of `founders.spectra` as datasets."""
    from ..founders.spectra import ALLELE_SPECTRA

    return {name: Dataset(name=name, sha256=e["sha256"], source="allele_spectrum",
                          provenance={k: v for k, v in e.items() if k not in ("file", "sha256")})
            for name, e in ALLELE_SPECTRA.items()}
