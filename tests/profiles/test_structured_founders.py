"""Structured founders as an opt-in of the UK-like population family (``structured_founders``;
D-0198 to D-0204): founders from K regions of the map, placed on their region's cells. With the
option off, every registered version builds exactly as before."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("msprime")
pytest.importorskip("demes")

from popstatgensim import profiles  # noqa: E402
from popstatgensim.founders import RegionMap  # noqa: E402
from popstatgensim.population.structure import HOME_DEME_ATTR  # noqa: E402
from popstatgensim.profiles.families.ukb_like import UK1900To1970  # noqa: E402

SITES = {"kind": "sites", "select": "array"}
STILL = {"stay": 1.0, "scale": 25.4, "long": 0.0}
SHORTCUT_HISTORY = {"migration": 1e-3, "t_merge": 100.0}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    d = tmp_path / "tscache"
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(d))
    return d


def _small(**kw):
    """Version 3's map with coalescent founders and a short run (cheap)."""
    sf = kw.pop("structured_founders", {"regions": 3, "history": {"curve": "uk_fitted@2"}})
    kw.setdefault("generations", 2)
    return profiles.population("uk_1900_1970@3", founders="coalescent", structured_founders=sf,
                               **kw)


def test_off_by_default_in_every_registered_version():
    reg = profiles.registry()
    for row in reg.list("population", include_retired=True):
        name = row["name"] if ":" in row["name"] else f"population:{row['name']}"
        for v in row["versions"]:
            p = reg.get(f"{name}@{v}")
            if isinstance(p.family, UK1900To1970):
                assert p.family.structured_founders is None
                assert "structured_founders" not in p.fixed


def test_spec_of_version_7_changes_only_the_founders_and_their_deme_map():
    base = profiles.population("uk_1900_1970@7")
    on = profiles.population("uk_1900_1970@7", structured_founders={
        "regions": 4, "history": {"migration": 0.002, "t_merge": 50.0}})
    a, b = base.spec(20000, seed=1).to_dict(), on.spec(20000, seed=1).to_dict()
    differ = sorted(k for k in a if json.dumps(a[k], sort_keys=True, default=str)
                    != json.dumps(b.get(k), sort_keys=True, default=str))
    assert differ == ["deme_map", "founders"]
    rm = on.family.region_map(20000)
    f = b["founders"]
    # the curve is the size curve's (uk_fitted@2); founders split by region population
    assert f["handoff_curve"] is True and f["runin"] == a["founders"]["runin"]
    n = sum(a["founders"]["samples"].values())
    counts = np.array(list(f["samples"].values()))
    assert counts.sum() == n and counts.size == rm.k == 4
    np.testing.assert_allclose(counts / n, rm.population / rm.population.sum(), atol=1e-4)
    D = np.asarray(b["deme_map"])
    assert D.shape == (4, rm.n_cells)
    np.testing.assert_allclose(D.sum(1), 1.0)
    for r in range(4):
        assert np.array_equal(np.flatnonzero(D[r] > 0), rm.cells(r))


def test_founders_are_placed_in_their_region_without_running_msprime(_cache):
    p = _small(dispersal=STILL, family_moves=None)
    pop = p.build(3000, seed=1, skip="pedigree_only", genome=SITES)
    assert not _cache.exists() or not any(_cache.iterdir())     # nothing simulated
    rm = p.family.region_map(3000)
    g0 = pop.individuals.generation_slice(0)
    deme = np.asarray(pop.individuals.deme)[g0]
    home = np.asarray(pop.individuals.attrs[HOME_DEME_ATTR])[g0].astype(np.int64)
    assert np.bincount(deme).size == 3
    ok = home >= 0
    assert ok.mean() > 0.9 and np.array_equal(rm.region[home[ok]], deme[ok])


def test_an_explicit_region_map():
    rm = _small().family.region_map(3000)
    two = RegionMap.from_labels((rm.region > 0).astype(np.int64), ("south", "north"))
    p = _small(structured_founders={"regions": two.to_dict(),
                                    "history": {"curve": "uk_fitted@2"}})
    d = p.spec(3000, seed=1, genome=SITES).to_dict()
    assert list(d["founders"]["samples"]) == ["south", "north"]
    bad = RegionMap.from_labels(np.array([0, 1]), ("a", "b"))
    with pytest.raises(ValueError, match="cells"):
        _small(structured_founders={"regions": bad.to_dict(),
                                    "history": {"curve": "uk_fitted@2"}}).spec(3000, seed=1, genome=SITES)


def test_refusals():
    with pytest.raises(ValueError, match="D-0198"):
        _small(generations=4, panmictic_runin=2).spec(3000, seed=1, genome=SITES)
    with pytest.raises(ValueError, match="not 'coalescent'"):
        _small(structured_founders={"regions": 3, "source": "shortcut",
                                    "history": SHORTCUT_HISTORY}).spec(3000, seed=1, genome=SITES)
    for sf in ({"regions": 3, "extra": 1}, {"regions": 0}, {"regions": 3, "source": "x"},
               {"history": {}}, {"regions": 3, "history": {"weights": [1, 2, 3]}}):
        with pytest.raises(ValueError):
            _small(structured_founders=sf)
    with pytest.raises(ValueError, match="founders: coalescent"):
        profiles.population("uk_1900_1970@3", structured_founders={"regions": 3})
    # a coalescent history that is not a size curve needs history.curve
    with pytest.raises(ValueError, match="not a size curve"):
        _small(structured_founders={"regions": 3}).spec(3000, seed=1, genome=SITES)


def test_shortcut_source_builds_with_a_size_curve():
    sc = {"regions": 3, "source": "shortcut", "history": SHORTCUT_HISTORY}
    curve = {"history": "uk_fitted@2", "ne_over_n": 0.82}
    p = profiles.population("uk_1900_1970@3", generations=2, structured_founders=sc,
                            size_curve=curve)
    assert p.family.founders == "independent"
    src, rm = p.family.founder_source(1000, 3000)
    assert src.kind == "shortcut" and src.K == rm.k == 3
    assert src.layout().region.size == 1000
    assert src.history is not None and src.history.curve == "uk_fitted@2"
    assert src.runin == 2.0 and src.base == {"kind": "independent", "n": 1000}
    spec = p.spec(3000, seed=1).to_dict()
    f = spec["founders"]
    assert f["kind"] == "shortcut" and f["runin"] == 2.0
    assert f["history"]["names"] == list(rm.names)
    assert len(spec["deme_map"]) == 3
    # a size curve still needs coalescent founders otherwise
    for sf in (None, {"regions": 3}):
        with pytest.raises(ValueError, match="size_curve needs founders"):
            profiles.population("uk_1900_1970@3", generations=2, structured_founders=sf,
                                size_curve=curve)


def test_shortcut_source_refuses_an_unset_regional_history():
    """Shortcut founders never fall back to RegionalHistory's placeholder m and T."""
    curve = {"history": "uk_fitted@2", "ne_over_n": 0.82}
    for hist, missing in (({}, "migration and t_merge"), ({"migration": 1e-3}, "t_merge"),
                          ({"t_merge": 100.0}, "migration")):
        with pytest.raises(ValueError, match=f"explicit regional history: set history {missing}"):
            profiles.population("uk_1900_1970@3", generations=2, size_curve=curve,
                                structured_founders={"regions": 3, "source": "shortcut",
                                                     "history": hist})
    # isolates make two more regions, so one region plus isolates still needs them
    with pytest.raises(ValueError, match="explicit regional history"):
        profiles.population("uk_1900_1970@3", generations=2, size_curve=curve,
                            structured_founders={"regions": 1, "isolates": True,
                                                 "source": "shortcut"})
    # one region has no migration or merge to set
    profiles.population("uk_1900_1970@3", generations=2, size_curve=curve,
                        structured_founders={"regions": 1, "source": "shortcut"})
    p = profiles.population("uk_1900_1970@3", generations=2, size_curve=curve,
                            structured_founders={"regions": 3, "source": "shortcut",
                                                 "history": {"migration": 2e-3, "t_merge": 50.0}})
    src, _ = p.family.founder_source(1000, 3000)
    assert src.history.migration == 2e-3 and src.history.t_merge == 50.0


def test_founder_draw_extras_are_open_ended():
    from popstatgensim.founders import FounderDraw

    class Mosaic:
        pass

    d = FounderDraw(region=np.array([0, 1]), region_names=["a", "b"],
                    extras={"ibd_label": Mosaic()})
    assert isinstance(d.extras["ibd_label"], Mosaic)
