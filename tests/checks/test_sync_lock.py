"""The sync lock and the findings that follow a changing document (design section 5.3): an old and a
new synthetic ``.tex`` (the fixtures' document and edited copies of it), and the CLI that writes the
lock. The real document is not needed."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from popstatgensim.checks.core.compile import make_lock, sync
from popstatgensim.checks.core.synclock import (LOCK_FORMAT, LockError, dump_lock, load_lock,
                                                moved_items)
from popstatgensim.checks.core.texdoc import TexDoc

pytest.importorskip("yaml")
from popstatgensim.checks.translation import load_translation  # noqa: E402

SYN = Path(__file__).parent / "fixtures" / "synthetic"
OLD = (SYN / "synthetic.tex").read_text()
T = load_translation(SYN / "translation")


def doc(*edits: tuple[str, str], text: str = OLD) -> TexDoc:
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return TexDoc.from_text(text)


LOCK = make_lock(T, doc())


def report(tex: TexDoc, lock=LOCK, t=T):
    return sync(copy.deepcopy(t), tex, lock=lock)


# -- the lock -------------------------------------------------------------------------------------

def test_the_lock_is_sorted_readable_and_deterministic():
    text = dump_lock(make_lock(T, doc()))
    assert text == dump_lock(make_lock(copy.deepcopy(T), doc()))
    d = json.loads(text)
    assert d["format"] == LOCK_FORMAT and list(d["anchors"]) == sorted(d["anchors"])
    assert d["anchors"]["box:Additive"]["roles"] == ["assumption"]
    assert d["anchors"]["label:eq:centered"]["roles"] == ["definition"]
    assert len(d["anchors"]["box:Additive"]["digest"]) == 16
    assert d["order"].index("box:Additive") < d["order"].index("box:Random-mating")
    assert text.endswith("}\n") and "\n  " in text                    # indented, one key per line
    assert load_lock(text) == d


def test_a_lock_that_cannot_be_read_is_an_error():
    with pytest.raises(LockError):
        load_lock("not json")
    with pytest.raises(LockError):
        load_lock('{"format": "other"}')


def test_nothing_is_reported_against_the_document_the_lock_was_made_from():
    r = report(doc())
    assert r.findings == [] and r.coverage["lock_anchors"] == len(LOCK["anchors"])


def test_no_lock_means_no_lock_findings():
    r = sync(copy.deepcopy(T), doc(("Mates are paired at random.", "Mates are paired uniformly.")))
    assert not r.of_kind("changed_statement", "reordered")


# -- changed_statement ----------------------------------------------------------------------------

def test_a_reworded_box_is_a_changed_statement_warning():
    r = report(doc(("Mates are paired at random.", "Mates are paired in proportion to their phenotype.")))
    [f] = r.of_kind("changed_statement")
    assert f.subject == "Random-mating" and f.severity == "warning" and f.line
    assert "check sync --accept" in f.message
    assert r.ok() and not r.ok(strict=True)


def test_a_reworded_definition_is_a_changed_statement():
    r = report(doc(("y_i := y_i - \\E[y_i]", "y_i := y_i - \\E[y_i] - c")))
    assert [f.subject for f in r.of_kind("changed_statement")] == ["eq:centered"]


def test_a_cosmetic_edit_is_not_a_change():
    r = report(doc(("Mates are paired at random.", "Mates   are\n  paired at  random."),
                   ("y_i := y_i - \\E[y_i]", "y_i := y_i \\, - \\E[y_i]")))
    assert r.findings == []


def test_accepting_clears_the_change():
    new = doc(("Mates are paired at random.", "Mates are paired uniformly."))
    assert report(new).of_kind("changed_statement")
    assert not report(new, make_lock(T, new)).of_kind("changed_statement")


# -- reordered ------------------------------------------------------------------------------------

def swap_boxes() -> TexDoc:
    a = OLD.index("\\begin{assumption}{GE-within}")
    b = OLD.index("\\begin{assumption}{Env-indep}")
    c = OLD.index("\\begin{assumption}{Effects-indep}")
    return TexDoc.from_text(OLD[:a] + OLD[b:c] + OLD[a:b] + OLD[c:])


def test_a_moved_assumption_is_a_reordered_note():
    r = report(swap_boxes())
    got = {f.subject for f in r.of_kind("reordered")}
    assert len(got) == 1 and got <= {"box:GE-within", "box:Env-indep"}
    f = r.of_kind("reordered")[0]
    assert f.severity == "note" and "changed its position" in f.message and r.ok(strict=True)
    # the claims that rest on the boxes are not what is reported
    assert not r.of_kind("changed_statement")


def test_moved_items_reports_a_smallest_set():
    assert moved_items(list("abcde"), list("abcde")) == []
    assert [m[0] for m in moved_items(list("abcde"), list("eabcd"))] == ["e"]
    assert [m[0] for m in moved_items(list("abcde"), list("acdeb"))] == ["b"]
    assert moved_items(list("abc"), list("xbc")) == []                  # a new anchor is not a move


# -- possible_scope_event -------------------------------------------------------------------------

def test_a_sentence_that_ends_an_assumption_but_is_not_anchored_is_flagged():
    new = doc(("The phenotypic variance is nevertheless unchanged:",
               "Here \\assumptionid{GE-within} no longer holds, since mates share relatives.\n"
               "The phenotypic variance is nevertheless unchanged:"))
    [f] = report(new, lock=None).of_kind("possible_scope_event")
    assert f.subject == "GE-within" and f.severity == "note" and "no longer holds" in f.message
    # needs no lock, and is a note: it never fails the command
    assert report(new).ok(strict=True)


@pytest.mark.parametrize("word", ["revoke", "replace", "no longer", "relax", "breaks"])
def test_each_trigger_word_is_noticed(word):
    new = doc(("The phenotypic variance is nevertheless unchanged:",
               f"We {word} \\assumptionid{{Large-N}} here.\nThe phenotypic variance is nevertheless unchanged:"))
    assert [f.subject for f in sync(copy.deepcopy(T), new).of_kind("possible_scope_event")] == ["Large-N"]


def test_anchored_and_unrelated_sentences_are_not_flagged():
    assert sync(copy.deepcopy(T), doc()).of_kind("possible_scope_event") == []      # the fixture revokes, anchored
    new = doc(("The phenotypic variance is nevertheless unchanged:",
               "We rely on \\assumptionid{Large-N} here, and revoke nothing else.\n"
               "Mates are replaced each generation.\nThe phenotypic variance is nevertheless unchanged:"))
    assert [f.subject for f in sync(copy.deepcopy(T), new).of_kind("possible_scope_event")] == ["Large-N"]
    new2 = doc(("The phenotypic variance is nevertheless unchanged:",
                "Mates are replaced each generation.\nThe phenotypic variance is nevertheless unchanged:"))
    assert not sync(copy.deepcopy(T), new2).of_kind("possible_scope_event")       # cites no assumption


def test_a_replaced_by_end_covers_its_sentence():
    t = copy.deepcopy(T)
    next(a for a in t.assumptions if a.get("box") == "Large-N")["ends"] = {"replaced_by": "Additive"}
    new = doc(("The phenotypic variance is nevertheless unchanged:",
               "We replace \\assumptionid{Large-N} by \\assumptionid{Additive}.\n"
               "The phenotypic variance is nevertheless unchanged:"))
    assert not sync(t, new).of_kind("possible_scope_event")


# -- the work list after a large revision ---------------------------------------------------------

def test_a_large_revision_yields_the_whole_work_list():
    new = doc(
        # untranslated_box: a new assumption
        ("\\section{Random mating}",
         "\\begin{assumption}{No-drift}{No drift}\nAllele frequencies do not drift.\n\\end{assumption}\n"
         "\\section{Random mating}"),
        # changed_statement: a reworded box
        ("Effect sizes do not depend on genotypes.", "Effect sizes depend weakly on genotypes."),
        # unclassified_display: a new labeled display
        ("The phenotypic variance is nevertheless unchanged:",
         "\\begin{equation}\\label{eq:new}\n  z = 1\n\\end{equation}\n"
         "Here \\assumptionid{Env-indep} is relaxed again.\n"
         "The phenotypic variance is nevertheless unchanged:"),
        # changed_equation: a claim's quoted display edited
        ("\\sum_{k=1}^{M} \\beta_k\\, x_{ik}", "\\sum_{k=1}^{M} 2\\beta_k\\, x_{ik}"),
        # stale_anchor: an anchor text removed
        ("for mates.", "for each mating pair."))
    r = report(new)
    kinds = {f.kind for f in r.findings}
    assert {"untranslated_box", "changed_statement", "unclassified_display", "changed_equation",
            "stale_anchor", "possible_scope_event"} <= kinds, r.format()
    assert [f.subject for f in r.of_kind("changed_statement")] == ["Effects-indep"]
    text = r.format()
    assert text.index("stale_anchor") < text.index("untranslated_box") < text.index("changed_statement")
    assert not r.ok()


# -- the command ----------------------------------------------------------------------------------

def test_cli_accept_writes_a_deterministic_lock_and_sync_then_uses_it(tmp_path, capsys):
    from popstatgensim.cli import main

    shutil.copytree(SYN, tmp_path / "w")
    d = tmp_path / "w" / "translation"
    assert main(["check", "sync", str(d)]) == 0 and not (d / "sync.lock").exists()
    assert main(["check", "sync", str(d), "--accept"]) == 0
    first = (d / "sync.lock").read_bytes()
    assert main(["check", "sync", str(d), "--accept"]) == 0
    assert (d / "sync.lock").read_bytes() == first
    capsys.readouterr()
    assert main(["check", "sync", str(d), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["findings"] == []
    tex = tmp_path / "w" / "synthetic.tex"
    tex.write_text(OLD.replace("Mates are paired at random.", "Mates are paired uniformly."))
    assert main(["check", "sync", str(d), "--json"]) == 0                       # a warning does not fail
    out = json.loads(capsys.readouterr().out)
    assert [f["kind"] for f in out["findings"]] == ["changed_statement"]
    assert main(["check", "sync", str(d), "--strict"]) == 1
    assert (d / "sync.lock").read_bytes() == first                              # only --accept writes it
    assert main(["check", "sync", str(d), "--lock", str(tmp_path / "other.lock"), "--accept"]) == 0
    assert (tmp_path / "other.lock").exists()
