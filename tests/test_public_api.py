"""The curated root API: every name resolves, imports are lazy and cheap, nothing optional loads."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import popstatgensim as psg

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(code: str) -> dict:
    env = dict(os.environ, PYTHONPATH=SRC)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_every_public_name_resolves():
    from popstatgensim import cohort, estimators, founders, mating, simulation, traits

    assert psg.Population is simulation.Population and psg.Cohort is cohort.Cohort
    assert psg.Additive is traits.Additive and psg.Transmission is traits.Transmission
    assert psg.Mating is mating.Mating and psg.founders is founders
    assert psg.estimators.greml is estimators.greml
    for name in psg.__all__:
        assert getattr(psg, name) is not None, name
    assert set(psg.__all__) <= set(dir(psg))
    with pytest.raises(AttributeError, match="no attribute"):
        psg.Populaton  # noqa: B018


def test_import_is_lazy_cheap_and_loads_no_optional_dependency():
    code = """
import json, sys, time
best = None
t = time.perf_counter()
import popstatgensim as psg
t_import = time.perf_counter() - t
loaded_early = [m for m in ("popstatgensim.simulation", "numba", "scipy") if m in sys.modules]
t = time.perf_counter()
for name in psg.__all__:
    getattr(psg, name)
t_all = time.perf_counter() - t
heavy = [m for m in ("matplotlib", "pandas", "falconer", "msprime") if m in sys.modules]
print(json.dumps({"import": t_import, "all": t_all, "early": loaded_early, "heavy": heavy}))
"""
    runs = [_run(code) for _ in range(3)]
    assert all(r["heavy"] == [] for r in runs)
    assert all(r["early"] == [] for r in runs)           # nothing heavy until a name is used
    assert min(r["import"] for r in runs) < 1.0
    # every subpackage and name, numba kernels included, with a warm cache: about half a second
    # on an idle node; the bound is generous because the test node is shared and the gate runs
    # this alongside the other xdist workers (6.5 s seen under that load)
    assert min(r["all"] for r in runs) < 15.0


def test_star_import():
    ns: dict = {}
    exec("from popstatgensim import *", ns)
    assert {"Population", "GenomeMap", "Architecture", "Mating", "founders", "estimators",
            "theory"} <= set(ns)
