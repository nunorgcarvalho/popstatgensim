"""Reading a .tex for boxes, labels, headings and quotes (design section 5.3), on a small synthetic
document (fixtures/synthetic/synthetic.tex) and on short inline sources. The user's real document
is read in test_psgw_texdoc.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from popstatgensim.checks.core.texdoc import (AnchorError, TexDoc, parse_anchor, squash,
                                              squash_contains)

SYN = Path(__file__).parent / "fixtures" / "synthetic" / "synthetic.tex"
DOC = TexDoc.from_file(SYN)


def line(pos):
    return DOC.line_of(pos)


# -- the synthetic document ----------------------------------------------------------------------

def test_boxes_are_found_with_kind_name_and_statement():
    assert [(b.id, b.kind) for b in DOC.boxes] == [
        ("Additive", "assumption"), ("GE-within", "assumption"), ("Env-indep", "assumption"),
        ("Effects-indep", "assumption"), ("Large-N", "approximation"), ("Random-mating", "assumption")]
    assert [b.pos for b in DOC.boxes] == sorted(b.pos for b in DOC.boxes)
    large = DOC.box_by_id["Large-N"]
    assert large.name == "Large population" and large.statement == "Mates are approximately unrelated."
    assert DOC.box_by_id["Additive"].statement.startswith("The phenotype is a sum of")
    assert "related" not in DOC.box_by_id["Random-mating"].statement.split("random")[-1]


def test_every_label_is_classified():
    kinds = {lab.name: lab.kind for lab in DOC.labels}
    assert kinds == {"sec:base": "heading", "sec:pheno": "heading", "eq:y": "display", "sec:var": "heading",
                     "eq:g": "display", "eq:vy": "display", "eq:centered": "display", "fig:ped": "float",
                     "sec:rm": "heading", "eq:draft": "display", "sec:am": "heading",
                     "eq:vy-am": "display"}
    assert {lab.name for lab in DOC.label_displays()} == {
        "eq:y", "eq:g", "eq:vy", "eq:centered", "fig:ped", "eq:draft", "eq:vy-am"}
    assert DOC.box_containing(DOC.locate({"label": "eq:y"}).pos).id == "Additive"


def test_a_label_resolves_to_the_innermost_display():
    loc = DOC.locate({"label": "eq:vy"})
    assert loc.text.startswith("\\begin{equation}") and "\\begin{aligned}" in loc.text
    assert "\\label" not in loc.text
    fig = DOC.locate({"label": "fig:ped"})
    assert fig.text.startswith("\\begin{figure}") and "A pedigree." in fig.text
    head = DOC.locate({"label": "sec:rm"})
    assert head.text == "Random mating"
    # a $$ display has no label but is found by quote
    q = DOC.locate({"quote": "$$ g_i \\perp e_i $$"})
    assert q.text == "$$ g_i \\perp e_i $$"


def test_headings_are_numbered_as_latex_numbers_them():
    assert [h.name for h in DOC.headings] == [
        "0 About this document", "1 Base model", "1.1 Phenotypes", "1.2 Variance", "2 Random mating",
        "2.1 Draft mating model", "3 Assortative mating"]
    assert DOC.section_name(DOC.box_by_id["Large-N"].pos) == "1.1 Phenotypes"
    assert DOC.section_name(DOC.locate({"label": "eq:vy-am"}).pos) == "3 Assortative mating"


def test_section_and_section_end_anchors():
    sec = DOC.locate({"section": "sec:base"})
    end = DOC.locate({"section_end": "sec:base"})
    assert DOC.text[end.pos:].startswith("\\section{Random mating}")      # the next section
    assert DOC.text[sec.pos:].startswith("\\section{Base model}")
    sub_end = DOC.locate({"section_end": "sec:var"})
    assert sub_end.pos == end.pos                                        # a subsection ends at the next section
    assert DOC.locate({"section": "Variance"}).text == "Variance"
    with pytest.raises(AnchorError) as e:
        DOC.locate({"section": "no such section"})
    assert e.value.reason == "missing"


def test_do_not_edit_block():
    ((a, b),) = DOC.do_not_edit
    assert DOC.text[a:].startswith("\\toagent{Do not edit below") and DOC.text[b:].startswith("\\toagent{You may edit")
    assert DOC.in_do_not_edit(DOC.locate({"label": "eq:draft"}).pos)
    assert DOC.in_do_not_edit(DOC.locate({"quote": "All populations require"}).pos)
    assert not DOC.in_do_not_edit(DOC.box_by_id["Random-mating"].pos)
    assert not DOC.in_do_not_edit(DOC.locate({"label": "eq:vy-am"}).pos)


def test_citations_lead_into_a_display():
    cited = lambda label: [c.id for c in DOC.lead_in_citations(DOC.locate({"label": label}).pos)]   # noqa: E731
    assert cited("eq:g") == ["Additive", "GE-within"]
    assert cited("eq:vy") == []                                  # the window starts after the previous display
    assert cited("eq:vy-am") == ["Random-mating", "Env-indep"]
    assert {c.id for c in DOC.citations} == {"Additive", "GE-within", "Random-mating", "Env-indep"}


def test_lines_are_for_messages_only():
    assert line(DOC.box_by_id["Additive"].pos) == 9


# -- quotes ----------------------------------------------------------------------------------------

def test_a_quote_matches_across_line_breaks_and_whitespace():
    q = "We now explicitly revoke the \\assumptionid{Random-mating} assumption."
    loc = DOC.locate({"quote": q})
    assert DOC.locate({"quote": "We now   explicitly\nrevoke the \\assumptionid{Random-mating} assumption."}).pos == loc.pos
    assert loc.text == q


def test_a_missing_or_ambiguous_quote_is_an_anchor_error():
    with pytest.raises(AnchorError) as e:
        DOC.locate({"quote": "this sentence is nowhere in the document"})
    assert e.value.reason == "missing"
    with pytest.raises(AnchorError) as e:
        DOC.locate({"quote": "Mates"})
    assert e.value.reason == "ambiguous" and len(e.value.matches) == 3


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


# -- tracked changes and sideways floats (psgw 4bfcd8a) --------------------------------------------

REV = r"""\section{Revised}
Intro \remove{old words \label{rm:inline}}\add{new words \label{add:inline}} outro.
\begin{removed}
\begin{assumption}{Gone}{Dropped box}
Statement.
\end{assumption}
\begin{equation}\label{eq:gone} a = b \end{equation}
\end{removed}
\begin{added}
\begin{equation}\label{eq:new} c = d \end{equation}
\end{added}
\begin{sidewaysfigure}
\caption{Wide picture \add{with $x$}.}\label{fig:wide}
\end{sidewaysfigure}
\begin{sidewaystable}
\caption{Wide table}\label{tab:wide}
\end{sidewaystable}
\adds{kept} \addendum{kept}
"""


def test_removed_text_and_boxes_are_not_seen():
    d = TexDoc.from_text(REV)
    assert d.boxes == []
    names = {lab.name for lab in d.labels}
    assert "eq:gone" not in names and "rm:inline" not in names
    assert {"add:inline", "eq:new"} <= names
    assert d.find_quote("old words") == []


def test_add_is_unwrapped_and_offsets_are_stable():
    d = TexDoc.from_text(REV)
    assert len(d.clean) == len(REV) and d.clean.count("\n") == REV.count("\n")
    assert len(d.find_quote("new words")) == 1
    assert d.find_quote("Intro new words")          # the macro and braces vanish from the flow
    assert d.clean.count("{kept}") == 2 and r"\addendum{kept}" in d.clean and r"\adds{kept}" in d.clean
    pos = REV.index(r"\label{eq:new}")
    assert d.line_of(pos) == REV[:pos].count("\n") + 1


def test_sideways_floats_are_floats():
    d = TexDoc.from_text(REV)
    wide = {lab.name: lab for lab in d.labels}
    assert wide["fig:wide"].kind == "float" and wide["tab:wide"].kind == "float"
    disp = wide["fig:wide"].display
    assert disp.env == "sidewaysfigure" and "Wide picture" in d.text_between(disp.pos, disp.end)
    assert wide["tab:wide"].display.env == "sidewaystable"
