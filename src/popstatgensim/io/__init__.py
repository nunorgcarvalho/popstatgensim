"""Persistence and export (design section 3).

- `save_population` / `load_population` (also ``pop.save(path)`` / ``Population.load(path)``):
  a population as explicit arrays and a JSON manifest, never pickles.
"""

from .population import load_population, read_manifest, save_population

__all__ = ["save_population", "load_population", "read_manifest"]
