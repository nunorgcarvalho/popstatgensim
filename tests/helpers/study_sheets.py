"""Study sheets used across the study tests (small enough to run in a second)."""

from __future__ import annotations

import copy


def minimal() -> dict:
    """The least a person writes: a genome, founders and one phase."""
    return {"population": {"genome": {"kind": "unlinked_sites", "n_sites": 120},
                           "founders": {"kind": "independent", "n": 80},
                           "schedule": [{"generations": 2}]}}


def traited() -> dict:
    """Traits, a seed pair, two phases (the second with assortative mating) and cohorts."""
    return {
        "population": {
            "genome": {"kind": "uniform", "n_sites": 150, "n_chrom": 2, "morgans": 2.0},
            "founders": {"kind": "independent", "n": 120},
            "traits": {"traits": [{"name": "y", "components": [
                {"kind": "additive", "var": 0.5, "n_causal": 60}, {"kind": "noise", "var": 0.5}]}]},
            "seed": {"project": 3, "replicate": 1},
            "schedule": [{"generations": 2},
                         {"generations": 3, "mating": {"assortment": {"on": "y", "r": 0.4}}}],
        },
        "cohorts": {"latest": {"generations": [-1]},
                    "parents": {"generations": [-2]},
                    "sample": {"from": "latest", "n": 50, "seed_key": 2}},
        "measurements": [{"id": "va", "quantity": "var(g)", "on": {"generation": "each"}},
                         {"id": "h2", "quantity": "var(g) / var(y)", "on": {"cohort": "sample"},
                          "args": {"trait": "y"}}],
    }


def structured() -> dict:
    """Two demes, a structure change with a deme map, a partners model and an added trait."""
    return {
        "population": {
            "genome": {"kind": "uniform", "n_sites": 100, "n_chrom": 2, "morgans": 1.0},
            "founders": {"kind": "independent", "n": 100},
            "traits": {"traits": [{"name": "y", "components": [
                {"kind": "additive", "var": 0.6}, {"kind": "noise", "var": 0.4}]}]},
            "seed": 11,
            "structure": {"sizes": [100]},
            "schedule": [{"generations": 1},
                         {"generations": 2, "mating": {"partners": {"q": [1.0, 0.2]}}}],
            "added_traits": [{"trait": {"name": "z", "components": [
                {"kind": "additive", "var": 0.5, "n_causal": 30}, {"kind": "noise", "var": 0.5}]},
                "after": 1}],
        },
    }


def demes() -> dict:
    """One founder deme split over two demes by probabilities, then over three."""
    return {
        "population": {
            "genome": {"kind": "unlinked_sites", "n_sites": 80},
            "founders": {"kind": "independent", "n": 80},
            "structure": {"sizes": [50, 50], "migration": [[0.9, 0.1], [0.1, 0.9]],
                          "names": ["deme0", "deme1"]},
            "deme_map": [[0.5, 0.5]],
            "schedule": [{"generations": 1},
                         {"generations": 1, "structure": {"sizes": [30, 30, 30]},
                          "deme_map": [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]}],
        },
    }


def copy_of(sheet: dict) -> dict:
    return copy.deepcopy(sheet)
