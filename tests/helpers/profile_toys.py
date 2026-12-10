"""Toy profile families and a writer of registry roots, for the tests of `popstatgensim.profiles`.

The families are small on purpose: a 2 x 2 grid population of a hundred or so people per
generation, and two ascertainment functions (a birth-year window with a sampled fraction, and one
that needs positions in a named frame).
"""

from __future__ import annotations

import os

import yaml

from popstatgensim.profiles import AscertainmentFamily, PopulationFamily


class ToyGrid(PopulationFamily, kind="toy_grid"):
    """A 2 x 2 grid of demes; birth years drawn during the run; optional twins."""

    generations: int = 3
    m: float = 0.1
    twins_mz: float = 0.0
    family_moves: float | None = None   # stands for a fitted population knob that can be None
    density: str | None = None          # a dataset name (data_fields)

    data_fields = ("density",)

    def validate(self):
        if self.generations < 1:
            raise ValueError("generations must be >= 1")

    def build(self, n_per_generation, slots, data):
        n = n_per_generation // 4 * 4
        mating = {"twins": {"mz": self.twins_mz, "dz": 0.0}} if self.twins_mz else {}
        return {
            "genome": slots["genome"],
            "founders": {"kind": "independent", "n": n},
            "traits": slots["traits"] or {"traits": [], "correlations": []},
            "mating": mating,
            "structure": {"sizes": [n // 4] * 4,
                          "migration": [[1 - self.m, self.m / 2, self.m / 2, 0.0],
                                        [self.m / 2, 1 - self.m, 0.0, self.m / 2],
                                        [self.m / 2, 0.0, 1 - self.m, self.m / 2],
                                        [0.0, self.m / 2, self.m / 2, 1 - self.m]],
                          "coords": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]},
            "deme_map": 0,
            "birth_years": {"method": "forward"},
            "schedule": [{"generations": self.generations}],
        }

    def slot_aspect(self, slot, aspect, value):
        assert (slot, aspect) == ("genome", "map_length")
        return float(value["morgans"])


class ToyWindow(AscertainmentFamily, kind="toy_window"):
    """Born in ``window``; a share ``fraction`` of them taken part."""

    window: tuple[int, int] = (1950, 1990)
    fraction: float

    def to_ascertainment(self, facts, data):
        from popstatgensim.cohort.ascertainment import AtRisk, Base, Ascertainment, Stage

        return Ascertainment(name="toy_window", stages=(
            Stage(name="eligible", at_risk=AtRisk(birth_year=self.window)),
            Stage(name="base", at_risk=AtRisk(stage="eligible"), link="log",
                  base=Base(rate=self.fraction))), sample=("base",))


class ToyCenters(AscertainmentFamily, kind="toy_centers"):
    """Needs positions in a frame (only what the requirements say; the design is a window)."""

    fraction: float = 0.5

    def to_ascertainment(self, facts, data):
        return ToyWindow(fraction=self.fraction).to_ascertainment(facts, data)


GENOME = {"kind": "uniform", "n_sites": 200, "n_chrom": 2, "morgans": 2.0}


def population_doc(version=1, *, status="draft", params=None, **extra):
    doc = {
        "profile": {"kind": "population", "name": "toy_pop", "version": version,
                    "status": status, "description": "a toy grid"},
        "family": "toy_grid",
        "params": {"generations": 3, "m": 0.1, "family_moves": 0.5,
                   **({} if params is None else params)},
        "slots": {"genome": {"default": dict(GENOME), "fit_relevant": ["map_length"]},
                  "traits": {"default": None}},
        "provides": {"birth_years": {"range": [1900, 2000]}, "sex": True, "twins": False,
                     "positions": {"frame": "toy_km", "at": ["birth", "home"]},
                     "pedigree_depth": 3},
        "size": {"unit": "per_generation", "fitted_at": [200], "valid": [100, 1000]},
        "targets": ["targets:toy_targets@1"],
        "provenance": {"note": "test"},
    }
    doc.update(extra)
    return doc


def window_doc(version=1, *, status="draft", params=None, name="toy_asc", **extra):
    doc = {
        "profile": {"kind": "ascertainment", "name": name, "version": version, "status": status},
        "family": "toy_window",
        "params": {"window": [1950, 1990], "fraction": 0.5} if params is None else params,
        "requires": {"birth_years": {"covering": [1950, 1990]}, "sex": True,
                     "twins": "optional"},
        "fitted_on": "population:toy_pop@1",
    }
    doc.update(extra)
    return doc


def simulation_doc(version=1, *, status="draft", **extra):
    doc = {
        "profile": {"kind": "simulation", "name": "toy_asc", "version": version,
                    "status": status},
        "population": "population:toy_pop@1",
        "ascertainment": "ascertainment:toy_asc@1",
        "cohort_yield": 0.25,
        "export_layout": "ukb_like",
    }
    doc.update(extra)
    return doc


def targets_doc(version=1, **extra):
    doc = {
        "profile": {"kind": "targets", "name": "toy_targets", "version": version,
                    "status": "released"},
        "level": "cohort", "source": "made up for tests",
        "entries": [{"name": "size", "statistic": "toy_size", "value": 50},
                    {"name": "female", "statistic": "toy_counts", "key": "female", "value": 20,
                     "use": "check"}],
    }
    doc.update(extra)
    return doc


def write_root(root, docs, defaults=None):
    """Write documents into a registry root: ``docs`` is a list of dicts with a profile block."""
    os.makedirs(root, exist_ok=True)
    for doc in docs:
        h = doc["profile"]
        d = os.path.join(root, h["kind"], h["name"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{h['version']}.yaml"), "w") as f:
            yaml.safe_dump(doc, f, sort_keys=False)
    if defaults is not None:
        with open(os.path.join(root, "registry.yaml"), "w") as f:
            yaml.safe_dump({"defaults": defaults}, f)
    return str(root)
