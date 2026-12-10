"""Population grids of real places: where people live, as an input to a map `Structure`.

A grid gives the number of people in each square cell of a projected map; `PopulationGrid.sizes`
turns it into offspring per cell for a simulated population of a given size, so the map's demes
hold people in proportion to the real population (`Structure.map` with ``n=`` those sizes and
``drop_empty=True``). Grids are population-side data: they say where a population lives, not how
a cohort is recruited from it.

Grids shipped (`POPULATION_GRIDS`, by name; `population_grid` loads one):

* ``"gb_1975_20km"``: Great Britain (with its islands; not Northern Ireland, the Isle of Man or
  the Channel Islands) in 1975, on the British National Grid in 20 km cells from the grid's
  origin (easting 0-660 km, northing 0-1220 km; 789 cells with people, 54.8 million people).
  Derived from GHS-POP R2023A (European Commission, Joint Research Centre), epoch 1975, 1 km,
  CC BY 4.0, by ``validation/gb_density_grid.py`` (provenance in the registry entry). 1975 is
  the data's earliest epoch, the nearest to the generations of a UK Biobank-like population
  (participants born 1937-1970 and their parents).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = ["POPULATION_GRIDS", "PopulationGrid", "population_grid"]

_DATA = os.path.join(os.path.dirname(__file__), "data")

#: Shipped grids: name -> file and provenance.
POPULATION_GRIDS: dict[str, dict] = {
    "gb_1975_20km": {
        "file": "gb_1975_20km.npz",
        "region": "Great Britain (England, Wales, Scotland and their islands)",
        "year": 1975,
        "crs": "British National Grid (EPSG:27700), km",
        "cell_km": 20.0,
        "source": ("GHS-POP R2023A, epoch 1975, 1 km, World Mollweide (ESRI:54009): Schiavina M., "
                   "Freire S., Carioli A., MacManus K. (2023), GHS-POP R2023A - GHS population "
                   "grid multitemporal (1975-2030), European Commission, Joint Research Centre, "
                   "doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE"),
        "url": ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/"
                "GHS_POP_E1975_GLOBE_R2023A_54009_1000/V1-0/tiles/"),
        "tiles": {   # sha256 of the downloaded zip files
            "R2_C17": "a6912db0d179dc6795fe1db0d4df55eef4a36dfa1ce372610bc6c408702ed4ff",
            "R2_C18": "bcb0dc438f06ecf055adfd0c9b32d148dab4f95b3600221b20576098b57837c8",
            "R2_C19": "cdfab16113a1068892c33adbf3f72fb352639abeef005a22d75327ea55ca5002",
            "R3_C18": "419678578d483e29df51c9bd294e367841a7a77e037003a4245523e2a236d4b0",
            "R3_C19": "8a6e90b1ee133840f6c69dd74ccdd114fb9919271f048a5ab4146c993b733f75",
            "R4_C18": "824dc41b6967b29d381b2ee68478312cb52631ea5351e4e1c4c0e45e8b989f53",
            "R4_C19": "cd93bd68413511f920714958b22ca85f3b77f9c151531cfa7a155e74d4fd7f93",
        },
        "license": ("CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); (c) European "
                    "Union, 1995-2026. Changes: reprojected, summed into cells, restricted to "
                    "Great Britain, rounded."),
        "derivation": ("validation/gb_density_grid.py: each 1 km pixel's center taken to WGS84 "
                       "(inverse Mollweide, sphere of 6,378,137 m), then to the National Grid "
                       "(Helmert to OSGB36, Transverse Mercator on Airy 1830); population summed "
                       "into the 20 km cell containing it; pixels outside Great Britain dropped "
                       "by a coarse latitude-longitude mask; rounded to whole people."),
        # sha256 of the int64 little-endian bytes of ix, iy and population, concatenated
        "sha256": "090ca4716215bb308623e3cf1e13da90f9a22f90f36ec94ec1420e050a8a6bce",
    },
}


@dataclass(frozen=True)
class PopulationGrid:
    """People per square cell of a projected map.

    Attributes
    ----------
    name : str
    cell : float
        Side of a cell (the map's units, km).
    origin : (float, float)
        Corner of cell (0, 0).
    nx, ny : int
        Grid dimensions (cells 0..nx-1 by 0..ny-1 from the origin, covering every cell with
        people).
    population : (ny, nx) int64 array
        People per cell, row-major as `Structure.map` numbers its demes (``iy * nx + ix``).
    provenance : dict
    """

    name: str
    cell: float
    origin: tuple[float, float]
    nx: int
    ny: int
    population: np.ndarray = field(repr=False)
    provenance: dict = field(repr=False, default_factory=dict)

    @property
    def total(self) -> int:
        return int(self.population.sum())

    def sizes(self, n: int, min_size: int = 0) -> np.ndarray:
        """(ny * nx,) int64 offspring per cell for a population of ``n`` per generation, in
        proportion to the people per cell, rounded by largest remainder (ties to the lower cell)
        so they add up to ``n``. Cells whose share would be under ``min_size`` get none, and
        their share goes to the others (a deme of a handful of people cannot form couples)."""
        w = self.population.ravel().astype(np.float64)
        n = int(n)
        if min_size > 0:
            for _ in range(100):
                exact = n * w / w.sum()
                drop = (w > 0) & (exact < min_size)
                if not drop.any():
                    break
                w = np.where(drop, 0.0, w)
        exact = n * w / w.sum()
        out = np.floor(exact).astype(np.int64)
        short = n - int(out.sum())
        if short > 0:
            order = np.lexsort((np.arange(w.size), -(exact - out)))
            out[order[:short]] += 1
        return out


def population_grid(name: str) -> PopulationGrid:
    """Load a shipped grid by name (`POPULATION_GRIDS`), checking its content against the
    recorded sha256."""
    if name not in POPULATION_GRIDS:
        raise ValueError(f"unknown population grid {name!r}; available: {sorted(POPULATION_GRIDS)}")
    meta = POPULATION_GRIDS[name]
    with np.load(os.path.join(_DATA, meta["file"])) as z:
        ix, iy, pop = (np.asarray(z[k], dtype=np.int64) for k in ("ix", "iy", "population"))
        cell, origin = float(z["cell"]), tuple(float(v) for v in z["origin"])
    h = hashlib.sha256(ix.astype("<i8").tobytes() + iy.astype("<i8").tobytes()
                       + pop.astype("<i8").tobytes()).hexdigest()
    if h != meta["sha256"]:
        raise ValueError(f"population grid {name!r}: content does not match its recorded sha256")
    if ix.min() < 0 or iy.min() < 0:
        raise ValueError(f"population grid {name!r} has cells before its origin")
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    grid = np.zeros((ny, nx), dtype=np.int64)
    grid[iy, ix] = pop
    return PopulationGrid(name=name, cell=cell, origin=origin, nx=nx, ny=ny, population=grid,
                          provenance=dict(meta))
