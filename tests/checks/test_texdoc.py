"""Reading a .tex for boxes, labels, headings and quotes (design section 5.3), on the copy of
relative_covariance.tex taken at psgw commit f0d1518 and on small synthetic sources."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from popstatgensim.checks.core.texdoc import (AnchorError, TexDoc, parse_anchor, squash,
                                              squash_contains)

FIXTURES = Path(__file__).parent / "fixtures"
TIMELINE = json.loads((FIXTURES / "psgw_v2_timeline.json").read_text())
DOC = TexDoc.from_file(FIXTURES / "relative_covariance.tex")


# -- the real document ---------------------------------------------------------------------------

def test_all_34_boxes_are_found_in_the_order_of_the_inventory():
    boxes = [b for b in TIMELINE if b["kind"] != "implicit"]
    assert len(boxes) == 34
    assert [b.id for b in DOC.boxes] == [b["id"] for b in boxes]
    assert [DOC.line_of(b.pos) for b in DOC.boxes] == [b["start"] for b in boxes]
    assert [b.pos for b in DOC.boxes] == sorted(b.pos for b in DOC.boxes)
    kinds = {b["id"]: b["kind"] for b in boxes}
    assert {b.id: b.kind for b in DOC.boxes} == kinds


def test_box_statements_stop_before_justification_and_related():
    st = DOC.box_by_id["Random-mates-unrelated"].statement
    assert st.startswith("Random mating results in roughly unrelated mates")
    assert "justification" not in st and "Two alleles chosen at random" not in st
    assert "related" not in DOC.box_by_id["Large-Ne"].statement.split("assume")[-1]
    assert DOC.box_by_id["No-convergence"].statement.startswith("The correlation in mates")


def test_every_label_is_classified():
    kinds = {}
    for lab in DOC.labels:
        kinds.setdefault(lab.kind, []).append(lab.name)
    assert len(DOC.labels) == 141
    assert len(kinds["heading"]) == 46 and len(kinds["float"]) == 13 and len(kinds["display"]) == 81
    assert kinds["other"] == ["item:rhog-hsq"]               # a label on a list item
    assert len(DOC.label_displays()) == 94


def test_a_label_resolves_to_the_innermost_display():
    loc = DOC.locate({"label": "eq:additive-pheno"})            # the subequations block
    assert loc.text.startswith("\\begin{subequations}") and "eq:additive-pheno-y" not in loc.text
    inner = DOC.locate({"label": "eq:additive-pheno-y"})        # one equation of it
    assert loc.pos < inner.pos and inner.end < loc.end
    assert DOC.line_of(inner.pos) == 217
    fig = DOC.locate({"label": "fig:step-sib"})
    assert fig.text.startswith("\\begin{figure}")
    head = DOC.locate({"label": "sec:random-mating"})
    assert head.text == "Additive genetics under random mating"


def test_headings_are_numbered_as_latex_numbers_them():
    names = {h.label: h.name for h in DOC.headings if h.label}
    assert names["sec:base-model"] == "1 Base model of genetic causality and transmission"
    assert names["sec:pheno-form"] == "1.1 Causal form of phenotypes"
    assert names["sec:am"].startswith("3 ")
    assert names["app:path-analysis"].startswith("B ")
    assert DOC.headings[0].name == "0 About this document"       # \setcounter{section}{-1}
    assert DOC.section_name(DOC.box_by_id["Large-Ne"].pos) == "2.1.2 Random mating"


def test_section_and_section_end_anchors():
    sec = DOC.locate({"section": "sec:base-model"})
    end = DOC.locate({"section_end": "sec:base-model"})
    assert DOC.line_of(sec.pos) == 203 and DOC.line_of(end.pos) == 1107   # the next \section
    by_title = DOC.locate({"section": "Hierarchy of information"})
    assert by_title.text == "Hierarchy of information"
    with pytest.raises(AnchorError) as e:
        DOC.locate({"section": "no such section"})
    assert e.value.reason == "missing"


def test_do_not_edit_blocks():
    lines = [(DOC.line_of(a), DOC.line_of(b)) for a, b in DOC.do_not_edit]
    assert lines == [(1123, 1147), (1754, 1756)]
    assert DOC.in_do_not_edit(DOC.locate({"quote": "The structure of all mating models should allow"}).pos)
    assert not DOC.in_do_not_edit(DOC.box_by_id["Random-mating"].pos)


def test_citations_lead_into_a_display():
    cited = {c.id for c in DOC.lead_in_citations(DOC.locate({"label": "eq:hsq-t"}).pos)}
    assert cited == {"GE-indep-within"}
    # the window starts after the previous display, so the two claims see different citations
    other = DOC.lead_in_citations(DOC.locate({"label": "eq:rhog-t"}).pos)
    assert [c.id for c in other] == ["GE-indep-within"] and other[0].pos > DOC.locate({"label": "eq:hsq-t"}).end
    assert DOC.lead_in_citations(DOC.locate({"label": "eq:var-x"}).pos) == []


# -- quotes ----------------------------------------------------------------------------------------

def test_a_quote_matches_across_line_breaks_and_whitespace():
    q = "We now explicitly revoke the \\assumptionid{Random-mating} assumption."
    loc = DOC.locate({"quote": q})
    assert DOC.line_of(loc.pos) == 1470
    assert DOC.locate({"quote": "We now   explicitly\nrevoke the \\assumptionid{Random-mating} assumption."}).pos == loc.pos


def test_a_missing_or_ambiguous_quote_is_an_anchor_error():
    with pytest.raises(AnchorError) as e:
        DOC.locate({"quote": "this sentence is nowhere in the document"})
    assert e.value.reason == "missing"
    with pytest.raises(AnchorError) as e:
        DOC.locate({"quote": "we"})
    assert e.value.reason == "ambiguous" and len(e.value.matches) > 1


SRC = r"""
\section{One}\label{sec:one}
Text.
\begin{equation}\label{eq:a}
 x = 1
\end{equation}
Again the same words appear here.
% a comment mentioning \label{eq:hidden} and the same words
\toagent{a note with \label{eq:note} and the same words and \begin{assumption}{Hidden}{h}\end{assumption}}
\section{Two}
Again the same words appear here.
\begin{equation}\label{eq:b}
 y = 2
\end{equation}
50\% of the same words.
"""


def test_near_picks_the_occurrence_closest_to_a_label():
    d = TexDoc.from_text(SRC)
    with pytest.raises(AnchorError):
        d.locate({"quote": "Again the same words appear here."})
    a = d.locate({"quote": "Again the same words appear here.", "near": "eq:a"})
    b = d.locate({"quote": "Again the same words appear here.", "near": "eq:b"})
    assert d.locate({"label": "eq:a"}).pos < a.pos < b.pos < d.locate({"label": "eq:b"}).pos
    assert d.section_name(a.pos) == "1 One" and d.section_name(b.pos) == "2 Two"


def test_comments_and_notes_are_never_searched():
    d = TexDoc.from_text(SRC)
    assert {lab.name for lab in d.labels} == {"sec:one", "eq:a", "eq:b"}
    assert d.boxes == []
    with pytest.raises(AnchorError):
        d.locate({"quote": "a comment mentioning"})
    assert d.find_quote("50\\% of the same words") != []      # an escaped percent is text


def test_unbalanced_braces_in_a_note_are_an_error():
    from popstatgensim.checks.core.texdoc import TexError

    with pytest.raises(TexError):
        TexDoc.from_text("\\toagent{never closed\n")


def test_squash_ignores_spacing_alignment_and_sizing_only():
    a = r"\rho_y\,\frac{\VAt}{\VYt}"
    b = r"\rho_y \frac{\VAt}{\VYt} \\ " + "\n" + r"&\;"
    assert squash(a) == squash(b)
    assert squash_contains(r"\hsqt \;:=\; \big(\frac{a}{b}\big) \\[4pt] &= 2", r"\frac{a}{b}")
    assert not squash_contains(r"x = \tfrac12 y", r"x = \tfrac13 y")
    assert not squash_contains("anything", "")


def test_parse_anchor_takes_exactly_one_kind():
    assert parse_anchor({"quote": "x", "near": "eq:a"}) == {"kind": "quote", "value": "x", "near": "eq:a"}
    for bad in ({}, {"box": "a", "label": "b"}, {"box": "a", "near": "x"}, {"line": 3}):
        with pytest.raises(ValueError):
            parse_anchor(bad)
