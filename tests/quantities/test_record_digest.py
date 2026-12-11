"""The record digest carries a behavior version and Falconer's version, so a record saved by
older behavior misses the cache instead of being reused."""

import numpy as np

from popstatgensim.estimators import result as result_mod
from popstatgensim.quantities import estimators as E

IDS = np.arange(5)
RDR = {"kind": "grm", "args": {"component": "rdr", "imputed": "falconer:best"}}
PED = {"kind": "grm", "args": {"component": "pedigree"}}
SNP = {"kind": "grm", "args": {}}


def _digest(spec):
    return E.RecordStore(None, specs={"r": spec}).digest("r", IDS)


def test_behavior_bump_changes_every_digest(monkeypatch):
    before = {k: _digest(s) for k, s in (("rdr", RDR), ("ped", PED), ("snp", SNP))}
    monkeypatch.setattr(E, "RECORD_BEHAVIOR", E.RECORD_BEHAVIOR + 1)
    after = {k: _digest(s) for k, s in (("rdr", RDR), ("ped", PED), ("snp", SNP))}
    assert all(before[k] != after[k] for k in before)
    assert len(set(after.values())) == 3


def test_digest_is_stable_without_a_bump():
    assert _digest(RDR) == _digest(RDR) != _digest(SNP)


def test_falconer_version_only_in_records_falconer_builds(monkeypatch):
    monkeypatch.setattr(result_mod, "_falconer_version", lambda: "v1")
    a = {k: _digest(s) for k, s in (("rdr", RDR), ("ped", PED))}
    monkeypatch.setattr(result_mod, "_falconer_version", lambda: "v2")
    b = {k: _digest(s) for k, s in (("rdr", RDR), ("ped", PED))}
    assert a["rdr"] != b["rdr"]
    assert a["ped"] == b["ped"]      # no Falconer in a pedigree GRM


def test_documented_in_the_module():
    assert "Bump it by hand" in open(E.__file__).read()
    assert E.RECORD_BEHAVIOR >= 2
