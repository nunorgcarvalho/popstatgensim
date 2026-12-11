"""checks.symbolic: every symbol a document writes, with or without a macro, is in the symbol table.

A macro the symbol table cannot map (``\\Ginfo_i``, ``\\Binfo_k``, ``V_Y``, ``\\dlin``, ``\\bbeta``)
makes an equation unreadable, and the checker then reports ``not_checkable`` or ``unread`` instead of a
verdict. These tests fail when a checked equation uses an unmapped symbol, so that it is caught
when the document gains a macro or the vocabulary loses a family.

The fixture ``fixtures/psgw_items_v3.json`` has the extractor's shape (schema 2) for fourteen items
of the 2026-12-11 psgw working tree that use those macros, with all of its definitions, and
``fixtures/psgw_macros_v3.sty`` is the ``tex/macros.sty`` of that day. To check the whole live
document, point ``PSGW_ROOT`` at the psgw checkout (opt-in, since the working tree of another
session may be mid-edit)::

    PSGW_ROOT=/n/groups/price/nuno/popstatgenwriteups pytest tests/checks/test_symbolic_unmapped.py
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("yaml")

from popstatgensim.checks.symbolic.document import (MacrosNotFound, check_document,
                                                    load_document)

FIXTURES = Path(__file__).parent / "fixtures"
ITEMS = FIXTURES / "psgw_items_v3.json"
MACROS = FIXTURES / "psgw_macros_v3.sty"

#: The equations the 2026-12-11 report named, and the macros that made them unreadable.
NAMED = {"eq:genetic-value": [r"\Ginfo_i"], "effect-size-square": [r"\Binfo_k"],
         "eq:variance-decomposition": ["V_Y", r"\Ginfo", r"\bbeta", "V_A"]}
# eq:lineal-dist (\dlin) also needs the lineal chain \Lin, which is a listed gap (KNOWN_GAPS).


def _report(path=ITEMS, macros=MACROS, raw=None):
    if raw is not None:
        path = Path(os.environ.get("TMPDIR", "/tmp")) / "psgw_items_unmapped_tmp.json"
        path.write_text(json.dumps(raw))
    doc, reader, vocab = load_document(path, macros)
    return check_document(doc, reader, vocab, probe=False)


@pytest.fixture(scope="module")
def report():
    return _report()


def test_no_new_unmapped_symbol_in_the_fixture(report):
    assert sorted(set(report.unmapped_symbols()) - KNOWN_GAPS) == []


def test_the_named_macros_are_mapped(report):
    """The macros of the 2026-12-11 report read as symbols (expanded, they are not unmapped)."""
    unmapped = report.unmapped_symbols()
    for sym in (r"\mathcal{G}_{i}", r"\mathcal{B}_{k}", "V_{Y}", "V_{A}", "V_{E}",
                r"\pmb{\beta}", r"d_{ij}^{(\mathcal{L})}", "h^{2}"):
        assert sym not in unmapped


def test_the_named_equations_are_read(report):
    by_id = {r.id: r for r in report.items}
    for iid in NAMED:
        text = by_id[iid].text()
        assert "undeclared-symbol" not in text, (iid, text)


def test_genetic_value_still_verifies(report):
    by_id = {r.id: r for r in report.items}
    assert by_id["eq:genetic-value"].status() == "verified"


def test_an_unmapped_symbol_is_reported_with_its_items():
    raw = json.loads(ITEMS.read_text())
    raw = copy.deepcopy(raw)
    for item in raw["items"]:
        if item["id"] == "eq:additive-pheno-g":
            item["tex"] = [r"g_i = \Foo_i"] if isinstance(item["tex"], list) else r"g_i = \Foo_i"
            item.pop("lines", None)
    unmapped = _report(raw=raw).unmapped_symbols()
    assert any("Foo" in sym for sym in unmapped)
    assert any("eq:additive-pheno-g" in ids for ids in unmapped.values())


def test_missing_macros_file_warns_and_leaves_macros_unmapped(tmp_path):
    items = tmp_path / "items.json"
    items.write_text(ITEMS.read_text())
    with pytest.warns(MacrosNotFound):
        doc, reader, vocab = load_document(items, None)
    rep = check_document(doc, reader, vocab, probe=False)
    assert not rep.macros_loaded
    unmapped = rep.unmapped_symbols()
    assert r"\Ginfo_{i}" in unmapped and r"\Binfo_{k}" in unmapped
    assert "no macros.sty was found" in rep.text()


def test_report_lists_unmapped_symbols(report):
    n = len(report.unmapped_symbols())
    assert f"Unmapped symbols (not in the symbol table): {n}:" in report.text()
    assert set(report.to_dict()["unmapped_symbols"]) == set(report.unmapped_symbols())


@pytest.mark.skipif(not os.environ.get("PSGW_ROOT"), reason="set PSGW_ROOT to check the live document")
def test_live_document_has_only_known_gaps(tmp_path):
    """Every unmapped symbol of the live relative_covariance.tex is one listed in KNOWN_GAPS."""
    root = Path(os.environ["PSGW_ROOT"])
    tex = root / "writeups/statistical_genetics/relative_covariance/relative_covariance.tex"
    out = tmp_path / "items.json"
    subprocess.run([sys.executable, str(root / "scripts/extract_items.py"), str(tex), "-o", str(out)],
                   check=True, cwd=root, capture_output=True)
    rep = _report(out, root / "tex/macros.sty")
    new = sorted(set(rep.unmapped_symbols()) - KNOWN_GAPS)
    assert not new, f"symbols the vocabulary does not map (add a family, or list them): {new}"


#: Symbols of untyped or not-yet-checkable items that the vocabulary leaves unmapped on purpose
#: (their meaning needs modelling, not a name): the chain and set operators of the pedigree sections
#: (\Lin, \Mu, \Tchain, \Tset, \Cpath, \Cset), the logical \Rightarrow, argument letters of a
#: function (t_c(a, b)), and the LD, co-path and gamma symbols of Section 1.7. Task 20261211-031847.
KNOWN_GAPS = {
    r"D_{k/l}^{(t)}", r"D_{kk}^{(t)}", r"D_{kl}^{(t)}", "M_{e}",
    r"\gamma_{k}^{(t)}", r"\mu", r"\rho", r"\hat{t}_{ij}",
    r"\Rightarrow", "a", "m",
    r"\overrightarrow{\mathcal{L}}", r"\overleftrightarrow{\mathcal{M}}",
    r"\overleftrightarrow{T}", r"\overleftrightarrow{\mathbb{T}}",
    r"\overleftrightarrow{\mathbb{T}}^{(t)}", r"\overrightarrow{T}_{1}",
    r"\overrightarrow{\mathbb{T}}^{(t)}",
    r"\bigcup_{t_F\leq t\leq\min(t_i,t_j)}", r"\bigcup_{t_B\leq t\leq\min(t_i,t_j)}",
    r"\bigsqcup_{u,v\in\{m,p\}}",
}
