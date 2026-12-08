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


# -- typed psgw markup ---------------------------------------------------------------------------

TYPED = TexDoc.from_file(Path(__file__).parent / "fixtures" / "typed" / "typed.tex")


def test_typed_and_starred_boxes_are_found():
    got = [(b.id, b.kind, b.category, b.starred) for b in TYPED.boxes]
    assert got == [("Additive-phenotype", "assumption", "S-eq", False),
                   ("Additive-phenotype-restated", "assumption", "S-eq", True),
                   ("Many-variants", "approximation", "P-meas", False)]
    assert TYPED.box_by_id["Additive-phenotype"].name == "Additive phenotype"
    assert TYPED.box_by_id["Many-variants"].statement == "The number of variants is large."


def test_a_claim_inside_a_box_is_not_part_of_its_statement():
    st = TYPED.box_by_id["Additive-phenotype"].statement
    assert "claim" not in st and "domain" not in st and "i \\in S" not in st
    assert TYPED.box_containing(TYPED.locate({"label": "eq:y"}).pos).id == "Additive-phenotype"


def test_untyped_box_still_parses_with_optional_group_absent():
    d = TexDoc.from_text("\\begin{assumption}{A}{Name}\nBody.\n\\end{assumption}\n")
    assert [(b.id, b.category, b.starred) for b in d.boxes] == [("A", None, False)]


def test_boxref_is_a_citation_beside_the_old_commands():
    got = [(c.id, c.kind) for c in TYPED.citations]
    assert got == [("Additive-phenotype", "assumption"), ("Many-variants", "approximation")]
    assert [c.id for c in TexDoc.from_text("See \\boxref{Nowhere}.").citations] == ["Nowhere"]
    assert TexDoc.from_text("See \\boxref{Nowhere}.").citations[0].kind == "box"
    # a scope event is still found when the cited box uses \boxref
    ev = TexDoc.from_text("\\boxref{Additive-phenotype} is revoked here. Other text.")
    assert ev.scope_event_sentences()[0][2] == ["Additive-phenotype"]


def test_hidden_blocks_are_blanked_and_printing_macros_unwrapped():
    clean = TYPED.clean
    assert len(clean) == len(TYPED.text)
    assert "\\claim" not in clean and "\\revokes" not in clean and "\\via" not in clean
    assert "R-mom" not in clean and "dependson" not in clean
    assert "\\stmt" not in clean and "\\term" not in clean
    assert "$\\V[y]=1$" in clean and "var-y" not in clean
    assert squash_contains(clean, "Then variants and ours appear.")
    assert TYPED.find_quote("R-mom") == [] and TYPED.find_quote("\\E[y] = 0") == []


def test_a_hidden_block_between_sentences_does_not_hide_or_split_the_sentences():
    q = TYPED.find_quote("The mean of $y$ is zero.")
    assert len(q) == 1
    assert len(TYPED.find_quote("Next the variance is $\\V[y]=1$.")) == 1


def test_via_line_leaves_the_display_intact():
    loc = TYPED.locate({"label": "eq:a"})
    assert "a &= b" in loc.text and "via" not in loc.text


def _fake_items():
    return {"schema_version": 1, "items": [{"id": "eq:y", "type": "display", "category": "S-eq"}],
            "labels": [], "edges": [], "definitions": [], "categories": {}}


def test_extractor_items_attach_and_are_looked_up():
    d = TexDoc.from_text("x").attach_items(_fake_items())
    assert d.item("eq:y")["category"] == "S-eq" and d.item("nope") is None
    with pytest.raises(Exception):
        TexDoc.from_text("x").items
    v2 = dict(_fake_items(), schema_version=2, categories={"S-eq": {"family": "structural", "label": "x"}})
    assert TexDoc.from_text("x").attach_items(v2).items["categories"]["S-eq"]["family"] == "structural"
    with pytest.raises(Exception):
        TexDoc.from_text("x").attach_items({"schema_version": 3})


def test_load_items_shells_out_to_the_extractor(tmp_path):
    fake = tmp_path / "extract.py"
    fake.write_text("import json,sys\nprint(json.dumps({'schema_version':1,'items':[{'id':'a'}],"
                    "'labels':[],'edges':[],'definitions':[],'categories':{}}))\n")
    d = TexDoc.from_text("x").load_items(script=str(fake))
    assert d.item("a") == {"id": "a"}
    with pytest.raises(Exception):
        TexDoc.from_text("x").load_items(script=str(tmp_path / "missing.py"))
    bad = tmp_path / "bad.py"
    bad.write_text("import sys\nsys.exit(2)\n")
    with pytest.raises(Exception):
        TexDoc.from_text("x").load_items(script=str(bad))


@pytest.mark.skipif(not __import__("os").environ.get("PSGW_EXTRACT_ITEMS")
                    or not __import__("os").environ.get("PSGW_CONFIG"),
                    reason="needs PSGW_EXTRACT_ITEMS and PSGW_CONFIG (copies of psgw's extractor and config.sty)")
def test_real_extractor_on_the_typed_fixture():
    d = TexDoc.from_file(Path(__file__).parent / "fixtures" / "typed" / "typed.tex").load_items()
    assert d.item("Additive-phenotype")["category"] == "S-eq"
    assert {"Additive-phenotype", "eq:y", "Many-variants"} <= {i["id"] for i in d.items["items"]}


# -- _sentence_around: the indexed version equals the scan from the start ------------------------

def _sentence_around_scan(doc, pos):
    from popstatgensim.checks.core.texdoc import _SENT_BREAK
    text = doc.clean
    a = 0
    for m in _SENT_BREAK.finditer(text, 0, pos):
        a = m.end()
    m = _SENT_BREAK.search(text, pos)
    b = m.start() + (1 if m.group(0)[:1] in ".!?" else 0) if m else len(text)
    return a, b


def test_sentence_around_equals_the_scan_at_every_position():
    docs = [DOC]
    import random
    rng = random.Random(3)
    pieces = ["A sentence. ", "e.g. this ", "\n\n", "\\begin{align} x \\end{align}", "\\item one ", "q? ", "!", ". ",
              "\\section{S} ", "word ", ".", " ", "\n \n", "cf. it "]
    for _ in range(30):
        docs.append(TexDoc("".join(rng.choice(pieces) for _ in range(60))))
    for d in docs:
        for pos in range(len(d.clean) + 1):
            assert d._sentence_around(pos) == _sentence_around_scan(d, pos), (d.name, pos)
