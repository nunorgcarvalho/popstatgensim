"""Reading a ``.tex`` document for boxes, labels, headings and quotes, and locating anchors in it.

Integration design section 5.3. The translation files tie every entry to a place in the document
by an **anchor**, never by a line number; this module finds those places. It reads the source
only (never edits it) and imports only the standard library.

What is read
------------
* **Boxes**: ``\\begin{assumption}{<id>}{<name>}`` and ``\\begin{approximation}{...}`` with their
  statement (the body before ``\\justification`` or ``\\related``).
* **Labels**: every ``\\label{...}``, classified by where it sits: ``display`` (a math
  environment, ``$$ ... $$`` or a subequations block), ``float`` (a figure or table), ``heading``
  (right after a section command) or ``other``. A label's *display* is the innermost such
  environment around it, so a label inside a figure or a table resolves to the float and its
  caption.
* **Headings**: ``\\section`` to ``\\subsubsection`` and ``\\paragraph``, with their number (honoring
  ``\\setcounter{section}{-1}`` and ``\\appendixsections``), label and extent.
* **Typed psgw markup**: boxes take an optional ``*`` and an optional ``[category]``
  (``\\begin{assumption*}[S-eq]{id}{name}``); hidden ``\\claim``, ``\\definition``, ``\\via`` and
  ``\\revokes`` blocks are blanked like notes; ``\\stmt{id}{..}`` and ``\\term[id]{..}`` print their last
  argument. For items, edges and definitions, :meth:`TexDoc.load_items` runs psgw's extractor
  (``scripts/extract_items.py``) as a subprocess and attaches its JSON (not vendored: the script
  changes with the markup); texdoc itself keeps offsets, squash, digests and do-not-edit regions.
* **Citations**: ``\\assumptionid{X}``, ``\\approximationid{X}`` and ``\\boxref{X}``.
* **Do-not-edit blocks**: from a ``\\toagent{Do not edit below this comment ...}`` marker to the
  next ``\\toagent{You may edit below this comment again.}`` (or the end of the document).

Tracked changes: ``\\remove{...}`` and the ``removed`` environment are blanked out of the clean
text like comments; ``\\add{...}`` is unwrapped to its content. ``sidewaysfigure`` and
``sidewaystable`` are floats like ``figure`` and ``table``.

Comments (``%`` to the end of the line) and the notes ``\\toagent``, ``\\toself``, ``\\todo`` and
``\\question`` are blanked out of the *clean* text, which has the same length as the source, so
every position is an offset into either. Nothing is searched in a comment or a note.

Anchors
-------
``Anchor`` objects of :mod:`.plan` (``kind`` and ``value``, optionally ``near``) are located by
:meth:`TexDoc.locate`:

=============  ==============================================================================
``box``        the ``\\begin`` of the box with that id; its text is the statement
``label``      the start of the label's display (a heading label: the heading); its text is
               the display's source
``quote``      a fragment of the source that occurs exactly once (whitespace normalized);
               with ``near: <label>``, the occurrence closest to that label
``section``    the section whose label (``sec:am``) or title is the value
``section_end``  the end of that section (the start of the next heading of its level or higher)
=============  ==============================================================================

A missing or ambiguous anchor raises :class:`AnchorError`. The order of the document is the
order of the located positions.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "AnchorError", "Box", "Citation", "Display", "Heading", "Label", "Located", "TexDoc", "TexError",
    "ANCHOR_KINDS", "NOTE_COMMANDS", "squash", "squash_contains", "normalize_space",
    "parse_anchor", "Finding", "SyncReport", "FAIL_KINDS", "WARN_KINDS",
]

ANCHOR_KINDS = ("box", "label", "quote", "section", "section_end")
NOTE_COMMANDS = ("toagent", "toself", "todo", "question")
BOX_ENVS = ("assumption", "approximation")
MATH_ENVS = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline",
             "multline*", "eqnarray", "eqnarray*", "subequations", "displaymath", "flalign", "flalign*"}
FLOAT_ENVS = {"figure", "figure*", "table", "table*", "longtable", "sidewaysfigure",
              "sidewaysfigure*", "sidewaystable", "sidewaystable*"}
HEADING_LEVELS = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}

_CITE_CMD = re.compile(r"\\(?:assumption|approximation)id\{[^}]*\}|\\boxref\{[^}]*\}")

# Hidden metadata of the typed markup: blanked like notes. Value is the number of brace groups.
HIDDEN_COMMANDS = {"claim": 2, "definition": 2, "via": 1, "revokes": 1}
# Printing macros of the typed markup: the macro is blanked, the last argument is read as text.
_STMT = re.compile(r"\\stmt(?![A-Za-z])\s*\{")
_TERM = re.compile(r"\\term(?![A-Za-z])\*?\s*(?:\[[^\]]*\])?\s*\{")
_SCOPE_WORDS = re.compile(r"\b(?:revok\w*|replac(?:e|es|ed|ing)|no\s+longer|break(?:s|ing)?|broken|relax(?:es|ed|ing)?)\b",
                          re.IGNORECASE)
_SENT_BREAK = re.compile(
    r"(?<!e\.g)(?<!i\.e)(?<!etc)(?<!cf)(?<!vs)[.!?](?=\s)|\n[ \t]*\n"
    r"|\\(?:begin|end)\{[A-Za-z]+\*?\}|\\(?:item|section|subsection|subsubsection|paragraph)(?![A-Za-z])")

_DO_NOT_EDIT = re.compile(r"Do not edit below this comment")
_MAY_EDIT = re.compile(r"You may edit below this comment again")


class TexError(ValueError):
    """The source cannot be read (unbalanced braces in a note, and the like)."""


class AnchorError(TexError):
    """An anchor is missing or ambiguous; ``reason`` is ``"missing"`` or ``"ambiguous"``."""

    def __init__(self, reason: str, message: str, matches: Sequence[int] = ()):
        super().__init__(message)
        self.reason = reason
        self.matches = tuple(matches)


# ------------------------------------------------------------------------------------------
# Text helpers
# ------------------------------------------------------------------------------------------

def normalize_space(text: str) -> str:
    """Collapse every run of whitespace to one space and strip the ends."""
    return " ".join(text.split())


_SIZING = r"\\(?:[Bb]ig{1,2}[lrm]?|[Bb]igg{1,2}[lrm]?|left|right)(?![A-Za-z])"
_SPACING = r"\\[,;:! ]|\\(?:quad|qquad|displaystyle|nonumber|notag)(?![A-Za-z])"
_SQUASH = re.compile("|".join([r"\\label\{[^}]*\}", _SIZING, _SPACING, r"\\\\(?:\[[^\]]*\])?", r"&",
                               r"\\hspace\*?\{[^}]*\}", r"\s+"]))


def squash(latex: str) -> str:
    """A form of LaTeX for comparing fragments: whitespace, spacing commands (``\\,``, ``\\;``,
    ``\\quad``), alignment marks (``&``, ``\\\\``), labels, ``\\nonumber`` and sizing commands
    (``\\big``, ``\\left``, ...) are removed. Nothing else changes, so an edited equation differs."""
    return _SQUASH.sub("", latex)


def squash_contains(display: str, fragment: str) -> bool:
    """Whether ``fragment`` occurs in ``display`` after both are squashed (and is not empty)."""
    f = squash(fragment)
    return bool(f) and f in squash(display)


def _read_group(text: str, i: int) -> tuple[str, int]:
    """The contents of the brace group whose ``{`` is at ``text[i]`` and the index after it."""
    if i >= len(text) or text[i] != "{":
        raise TexError(f"expected '{{' at offset {i}")
    depth, j = 0, i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j], j + 1
        j += 1
    raise TexError(f"unbalanced braces from offset {i}")


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _blank_comments(text: str) -> str:
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "%":
            j = text.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
            continue
        i += 1
    return "".join(out)


def _blank_span(chars: list[str], a: int, b: int) -> None:
    for k in range(a, b):
        if chars[k] != "\n":
            chars[k] = " "


# ------------------------------------------------------------------------------------------
# Parsed pieces
# ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Heading:
    level: int                 # 1 section, 2 subsection, 3 subsubsection, 4 paragraph
    title: str
    number: str                # "1.2", "A", "0"; "" for a starred heading
    label: str | None
    pos: int                   # the start of the command
    end: int                   # the start of the next heading of this level or higher
    head_end: int = 0          # after the title group and a label that follows it

    @property
    def name(self) -> str:
        """``"1.2 Causal form of phenotypes"``: the number and the title."""
        return f"{self.number} {self.title}".strip()


@dataclass(frozen=True)
class Box:
    id: str
    kind: str                  # assumption | approximation
    name: str
    pos: int                   # the start of \begin{...}
    end: int                   # after \end{...}
    body: tuple[int, int]      # offsets of the body in the source
    statement: str             # the body before \justification and \related, whitespace normalized
    category: str | None = None  # the optional [category] of a typed box (S-eq, R-mom, ...)
    starred: bool = False        # \begin{assumption*}: a restated box


@dataclass(frozen=True)
class Display:
    """A math environment, ``$$ ... $$`` block or float: the place a label or a claim lives."""
    env: str                   # equation, align, subequations, $$, figure, table, ...
    pos: int
    end: int
    kind: str                  # "display" or "float"


@dataclass(frozen=True)
class Label:
    name: str
    pos: int                   # the \label command
    kind: str                  # display | float | heading | other
    display: Display | None    # its display or float; None for a heading label or "other"
    heading: Heading | None    # the heading it labels, for kind heading


@dataclass(frozen=True)
class Citation:
    id: str
    kind: str                  # assumption | approximation | box (a \boxref of a box not in this document)
    pos: int


@dataclass(frozen=True)
class Located:
    """Where an anchor is: ``pos`` (its start), ``end``, and the source ``text`` it stands for."""
    kind: str
    value: str
    pos: int
    end: int
    text: str


# ------------------------------------------------------------------------------------------
# The document
# ------------------------------------------------------------------------------------------

class TexDoc:
    """A parsed ``.tex`` source. Construct with :meth:`from_text` or :meth:`from_file`."""

    def __init__(self, text: str, name: str | None = None):
        self.name = name
        self.text = text
        self.digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
        commented = _blank_comments(text)
        self.do_not_edit: list[tuple[int, int]] = self._find_do_not_edit(commented)
        self._ghost: set[int] = set()    # offsets of unwrapped typed macros: no text, not even a space
        self.clean = self._blank_typed(self._blank_revisions(self._blank_notes(commented)))
        self._items: dict[str, Any] | None = None
        self._sent_cache: tuple[str, list[int], list[int]] | None = None
        self._envs = self._scan_envs()
        self.headings = self._scan_headings()
        self.boxes = self._scan_boxes()
        self.displays = [e for e in self._envs if e.kind in ("display", "float")]
        self.labels = self._scan_labels()
        self.citations = self._scan_citations()
        self._norm: tuple[str, list[int]] | None = None
        self.box_by_id = {b.id: b for b in self.boxes}
        self.label_by_name: dict[str, list[Label]] = {}
        for lab in self.labels:
            self.label_by_name.setdefault(lab.name, []).append(lab)

    @classmethod
    def from_text(cls, text: str, name: str | None = None) -> "TexDoc":
        return cls(text, name)

    @classmethod
    def from_file(cls, path) -> "TexDoc":
        with open(path, encoding="utf-8") as f:
            return cls(f.read(), str(path))

    # -- reading ---------------------------------------------------------------------------

    def line_of(self, pos: int) -> int:
        """The 1-based line of an offset (for messages; anchors never use lines)."""
        return bisect.bisect_right(self._line_starts, pos)

    @staticmethod
    def _find_do_not_edit(commented: str) -> list[tuple[int, int]]:
        spans, start = [], None
        for m in re.finditer(r"\\toagent\s*\{", commented):
            try:
                body, _ = _read_group(commented, m.end() - 1)
            except TexError:
                continue
            if start is None and _DO_NOT_EDIT.search(body):
                start = m.start()
            elif start is not None and _MAY_EDIT.search(body):
                spans.append((start, m.start()))
                start = None
        if start is not None:
            spans.append((start, len(commented)))
        return spans

    @staticmethod
    def _blank_notes(commented: str) -> str:
        chars = list(commented)
        pattern = re.compile(r"\\(?:" + "|".join(NOTE_COMMANDS) + r")(?![A-Za-z])\s*\{")
        for m in pattern.finditer(commented):
            try:
                _, end = _read_group(commented, m.end() - 1)
            except TexError as e:
                raise TexError(f"in a note near line {commented.count(chr(10), 0, m.start()) + 1}: "
                               f"{e}") from None
            _blank_span(chars, m.start(), end)
        return "".join(chars)

    def _blank_typed(self, clean: str) -> str:
        """Apply the typed psgw markup to the clean text, keeping every offset and line.

        Hidden metadata (``\\claim``, ``\\definition``, ``\\via``, ``\\revokes``) prints nothing, so it is
        blanked whole, like a note: an anchor or a quoted fragment never matches inside it. ``\\stmt{id}{$..$}``
        and ``\\term[id]{..}`` print their last argument, so only the macro, the id and the braces around
        that argument are blanked.
        """
        chars = list(clean)
        pattern = re.compile(r"\\(" + "|".join(HIDDEN_COMMANDS) + r")(?![A-Za-z])")
        for m in pattern.finditer(clean):
            if chars[m.start()] == " ":      # inside an earlier blanked span
                continue
            i = m.end()
            try:
                for _ in range(HIDDEN_COMMANDS[m.group(1)]):
                    _, i = _read_group(clean, _skip_space(clean, i))
            except TexError as e:
                raise TexError(f"in \\{m.group(1)} near line {clean.count(chr(10), 0, m.start()) + 1}: "
                               f"{e}") from None
            _blank_span(chars, m.start(), i)
        out = "".join(chars)
        chars = list(out)
        for pat, skip_groups in ((_STMT, 1), (_TERM, 0)):
            for m in pat.finditer(out):
                if chars[m.start()] == " ":
                    continue
                first_open = m.end() - 1
                try:
                    if skip_groups:    # \stmt{id}{...}: the id is dropped, the second group printed
                        _, j = _read_group(out, first_open)
                        open2 = _skip_space(out, j)
                        _, end = _read_group(out, open2)
                        _blank_span(chars, m.start(), open2 + 1)
                        self._ghost.update(range(m.start(), open2 + 1))
                    else:
                        _, end = _read_group(out, first_open)
                        _blank_span(chars, m.start(), first_open + 1)
                        self._ghost.update(range(m.start(), first_open + 1))
                except TexError as e:
                    raise TexError(f"in a typed macro near line {out.count(chr(10), 0, m.start()) + 1}: "
                                   f"{e}") from None
                _blank_span(chars, end - 1, end)
                self._ghost.add(end - 1)
        return "".join(chars)

    @staticmethod
    def _blank_revisions(clean: str) -> str:
        """Apply the tracked-change markup to the clean text, keeping every offset and line.

        ``\\remove{...}`` and ``\\begin{removed} ... \\end{removed}`` are text being taken out:
        blanked whole, so a box or label inside one is not seen. ``\\add{...}`` is text being
        introduced: only the macro and its braces are blanked, so the content reads as ordinary
        text. (``\\begin{added}`` is a plain environment and needs nothing.)
        """
        chars = list(clean)
        pattern = re.compile(r"\\(remove|add)(?![A-Za-z])\s*\{|\\begin\{removed\}")
        pos = 0
        while True:
            m = pattern.search(clean, pos)
            if m is None:
                break
            if m.group(0).startswith("\\begin"):
                depth, j = 1, m.end()
                for e in re.finditer(r"\\(begin|end)\{removed\}", clean[m.end():]):
                    depth += 1 if e.group(1) == "begin" else -1
                    if depth == 0:
                        j = m.end() + e.end()
                        break
                else:
                    j = len(clean)    # unterminated: the rest of the document is removed
                _blank_span(chars, m.start(), j)
                pos = j
                continue
            try:
                _, end = _read_group(clean, m.end() - 1)
            except TexError as e:
                raise TexError(f"in \\{m.group(1)} near line {clean.count(chr(10), 0, m.start()) + 1}: "
                               f"{e}") from None
            if m.group(1) == "remove":
                _blank_span(chars, m.start(), end)
                pos = end
            else:    # unwrap: blank the macro name and braces, then keep scanning the content
                _blank_span(chars, m.start(), m.end())
                _blank_span(chars, end - 1, end)
                pos = m.end()
        return "".join(chars)

    def in_do_not_edit(self, pos: int) -> bool:
        """Whether an offset lies inside a do-not-edit block."""
        return any(a <= pos < b for a, b in self.do_not_edit)

    def _scan_envs(self) -> list[Display]:
        stack: list[tuple[str, int]] = []
        out: list[Display] = []
        for m in re.finditer(r"\\(begin|end)\{([A-Za-z]+\*?)\}", self.clean):
            which, name = m.groups()
            if which == "begin":
                stack.append((name, m.start()))
                continue
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == name:
                    _, start = stack.pop(k)
                    del stack[k:]
                    if name in MATH_ENVS:
                        out.append(Display(name, start, m.end(), "display"))
                    elif name in FLOAT_ENVS:
                        out.append(Display(name, start, m.end(), "float"))
                    break
        # $$ ... $$ blocks (not inside an environment that already is a math display)
        inside = [d for d in out if d.kind == "display"]
        marks = [m.start() for m in re.finditer(r"(?<!\\)\$\$", self.clean)]
        for a, b in zip(marks[0::2], marks[1::2]):
            if not any(d.pos <= a < d.end for d in inside):
                out.append(Display("$$", a, b + 2, "display"))
        return sorted(out, key=lambda d: (d.pos, -d.end))

    def _scan_headings(self) -> list[Heading]:
        raw: list[tuple[int, int, str, str, str | None, bool]] = []
        pat = re.compile(r"\\(section|subsection|subsubsection|paragraph)(\*?)\s*(?:\[[^\]]*\])?\s*\{")
        for m in pat.finditer(self.clean):
            try:
                title, end = _read_group(self.clean, m.end() - 1)
            except TexError:
                continue
            label = None
            lm = re.match(r"\s*\\label\{([^}]*)\}", self.clean[end:])
            if lm:
                label, end = lm.group(1), end + lm.end()
            raw.append((m.start(), end, m.group(1), normalize_space(title), label, bool(m.group(2))))
        counters = [self._section_start() or 0, 0, 0, 0]
        appendix_at = None
        am = re.search(r"\\appendixsections", self.clean)
        if am:
            appendix_at = am.start()
        out: list[Heading] = []
        was_appendix = False
        for k, (pos, hend, cmd, title, label, starred) in enumerate(raw):
            level = HEADING_LEVELS[cmd]
            in_appendix = appendix_at is not None and pos > appendix_at
            if in_appendix and not was_appendix:
                counters = [0, 0, 0, 0]
                was_appendix = True
            if starred or level > 3:
                number = ""   # unnumbered (article's secnumdepth is 3)
            else:
                counters[level - 1] += 1
                for j in range(level, 4):
                    counters[j] = 0
                head = (chr(ord("A") + counters[0] - 1) if in_appendix else str(counters[0]))
                number = ".".join([head] + [str(c) for c in counters[1:level]]) if level > 1 else head
            end = len(self.clean)
            for pos2, _, cmd2, *_ in raw[k + 1:]:
                if HEADING_LEVELS[cmd2] <= level:
                    end = pos2
                    break
            out.append(Heading(level, title, number, label, pos, end, hend))
        return out

    def _section_start(self) -> int | None:
        m = re.search(r"\\setcounter\{section\}\{(-?\d+)\}", self.clean)
        return int(m.group(1)) if m else None

    def _scan_boxes(self) -> list[Box]:
        out = []
        for m in re.finditer(r"\\begin\{(assumption|approximation)(\*?)\}", self.clean):
            kind, starred, i = m.group(1), bool(m.group(2)), m.end()
            category = None
            j = _skip_space(self.clean, i)
            if self.clean[j:j + 1] == "[":
                close = self.clean.find("]", j)
                if close < 0:
                    continue
                category = self.clean[j + 1:close].strip() or None
                i = close + 1
            try:
                bid, i = _read_group(self.clean, _skip_space(self.clean, i))
                name, i = _read_group(self.clean, _skip_space(self.clean, i))
            except TexError:
                continue
            e = re.compile(r"\\end\{" + kind + re.escape(m.group(2)) + r"\}").search(self.clean, i)
            if e is None:
                continue
            body = self.clean[i:e.start()]
            cut = re.search(r"\\(?:justification|related)\s*\{", body)
            statement = normalize_space(re.sub(r"\\label\{[^}]*\}", "", body[:cut.start()] if cut else body))
            out.append(Box(bid.strip(), kind, normalize_space(name), m.start(), e.end(), (i, e.start()),
                           statement, category, starred))
        return out

    def _scan_labels(self) -> list[Label]:
        heading_label = {h.label: h for h in self.headings if h.label}
        out = []
        for m in re.finditer(r"\\label\{([^}]*)\}", self.clean):
            name, pos = m.group(1), m.start()
            h = heading_label.get(name)
            if h is not None and h.pos < pos < h.head_end:
                out.append(Label(name, pos, "heading", None, h))
                continue
            enclosing = [d for d in self.displays if d.pos <= pos < d.end]
            if enclosing:
                d = max(enclosing, key=lambda d: (d.pos, -d.end))
                out.append(Label(name, pos, d.kind, d, None))
            else:
                out.append(Label(name, pos, "other", None, None))
        return out

    def _scan_citations(self) -> list[Citation]:
        out = []
        for m in re.finditer(r"\\(assumption|approximation)id\{([^}]*)\}|\\boxref\{([^}]*)\}", self.clean):
            if m.group(3) is not None:    # \boxref cites a box of either kind
                bid = m.group(3).strip()
                box = next((b for b in self.boxes if b.id == bid), None)
                out.append(Citation(bid, box.kind if box else "box", m.start()))
            else:
                out.append(Citation(m.group(2).strip(), m.group(1), m.start()))
        return out

    # -- the extractor's items ------------------------------------------------------------

    @property
    def items(self) -> dict[str, Any]:
        """The extractor JSON (schema_version 1 or 2; 2 only changes ``categories`` to {code: {family, label}}): ``items``, ``labels``, ``edges``, ``definitions``,
        ``categories``, ... Set by :meth:`load_items` or :meth:`attach_items`; raises if neither ran."""
        if self._items is None:
            raise TexError("no extractor items loaded: call load_items() or attach_items() first")
        return self._items

    def attach_items(self, data: Mapping[str, Any]) -> "TexDoc":
        """Use an already-computed extractor JSON (a dict) for this document."""
        if data.get("schema_version") not in (1, 2):
            raise TexError(f"unsupported extractor schema_version {data.get('schema_version')!r}")
        self._items = dict(data)
        return self

    def load_items(self, script=None, config=None) -> "TexDoc":
        """Run psgw's ``scripts/extract_items.py`` on this source and attach its JSON.

        The script is found from ``script``, else ``$PSGW_EXTRACT_ITEMS``; ``config`` (psgw's
        ``tex/config.sty``, which declares the categories) from the argument, else
        ``$PSGW_CONFIG``, else the extractor's own lookup from the ``.tex``'s ``\\input@path``. The source
        is written to a temporary file, so the document need not be on disk; the script is run as a
        subprocess and nothing is imported from it.
        """
        import json, os, subprocess, sys, tempfile
        script = script or os.environ.get("PSGW_EXTRACT_ITEMS")
        if not script or not os.path.exists(script):
            raise TexError("extractor script not found: pass script= or set PSGW_EXTRACT_ITEMS")
        config = config or os.environ.get("PSGW_CONFIG")
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "doc.tex")
            with open(src, "w", encoding="utf-8") as f:
                f.write(self.text)
            cmd = [sys.executable, "-I", str(script), src] + (["--config", str(config)] if config else [])
            r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise TexError(f"extractor failed: {r.stderr.strip()[:300]}")
        return self.attach_items(json.loads(r.stdout))

    def item(self, id: str) -> dict[str, Any] | None:
        """The extractor item with this id (a box id, display label or statement id), or None."""
        return next((it for it in self.items["items"] if it.get("id") == id), None)

    # -- sections --------------------------------------------------------------------------

    def heading_at(self, pos: int) -> Heading | None:
        """The deepest heading whose extent contains ``pos``."""
        best = None
        for h in self.headings:
            if h.pos <= pos < h.end and (best is None or h.level >= best.level):
                best = h
        return best

    def section_name(self, pos: int) -> str | None:
        """``"1.1 Causal form of phenotypes"`` for the heading around ``pos``."""
        h = self.heading_at(pos)
        return h.name if h else None

    def find_heading(self, value: str) -> list[Heading]:
        """Headings whose label equals ``value``, else whose title does."""
        by_label = [h for h in self.headings if h.label == value]
        return by_label or [h for h in self.headings if h.title == normalize_space(value)]

    # -- quotes ----------------------------------------------------------------------------

    def _normalized(self) -> tuple[str, list[int]]:
        """The clean text with whitespace runs collapsed, and each character's source offset."""
        if self._norm is None:
            chars: list[str] = []
            where: list[int] = []
            prev_space = True
            for i, c in enumerate(self.clean):
                if i in self._ghost:
                    continue
                if c.isspace():
                    if not prev_space:
                        chars.append(" ")
                        where.append(i)
                    prev_space = True
                else:
                    chars.append(c)
                    where.append(i)
                    prev_space = False
            self._norm = ("".join(chars), where)
        return self._norm

    def find_quote(self, fragment: str) -> list[tuple[int, int]]:
        """Every ``(start, end)`` source span where the whitespace-normalized fragment occurs."""
        frag = normalize_space(fragment)
        if not frag:
            return []
        norm, where = self._normalized()
        out, i = [], norm.find(frag)
        while i >= 0:
            out.append((where[i], where[i + len(frag) - 1] + 1))
            i = norm.find(frag, i + 1)
        return out

    # -- anchors ---------------------------------------------------------------------------

    def locate(self, anchor: Any) -> Located:
        """Find an anchor (an object with ``kind``, ``value`` and ``near``, or a mapping)."""
        kind, value, near = _anchor_parts(anchor)
        if kind == "box":
            box = self.box_by_id.get(value)
            if box is None:
                raise AnchorError("missing", f"no assumption or approximation box with id {value!r}")
            return Located(kind, value, box.pos, box.end, box.statement)
        if kind == "label":
            return self._locate_label(value)
        if kind == "quote":
            return self._locate_quote(value, near)
        if kind in ("section", "section_end"):
            hits = self.find_heading(value)
            if not hits:
                raise AnchorError("missing", f"no section with label or title {value!r}")
            if len(hits) > 1:
                raise AnchorError("ambiguous", f"{len(hits)} sections match {value!r}",
                                  [h.pos for h in hits])
            h = hits[0]
            pos = h.pos if kind == "section" else h.end
            return Located(kind, value, pos, h.end, h.title)
        raise AnchorError("missing", f"unknown anchor kind {kind!r}; known: {ANCHOR_KINDS}")

    def _locate_label(self, name: str) -> Located:
        hits = self.label_by_name.get(name, [])
        if not hits:
            raise AnchorError("missing", f"no \\label{{{name}}}")
        if len(hits) > 1:
            raise AnchorError("ambiguous", f"\\label{{{name}}} occurs {len(hits)} times",
                              [h.pos for h in hits])
        lab = hits[0]
        if lab.kind == "heading":
            h = lab.heading
            return Located("label", name, h.pos, h.end, h.title)
        if lab.display is not None:
            d = lab.display
            return Located("label", name, d.pos, d.end, self.text_between(d.pos, d.end))
        return Located("label", name, lab.pos, lab.pos, "")

    def _locate_quote(self, fragment: str, near: str | None) -> Located:
        spans = self.find_quote(fragment)
        if not spans:
            raise AnchorError("missing", f"the quoted text does not occur: {_shorten(fragment)!r}")
        if len(spans) > 1:
            if near is None:
                raise AnchorError("ambiguous", f"the quoted text occurs {len(spans)} times "
                                  f"(add `near:` a label): {_shorten(fragment)!r}", [a for a, _ in spans])
            ref = self._locate_label(near).pos
            dist = sorted((abs(a - ref), a, b) for a, b in spans)
            if dist[0][0] == dist[1][0]:
                raise AnchorError("ambiguous", f"two occurrences are equally near {near!r}: "
                                  f"{_shorten(fragment)!r}", [dist[0][1], dist[1][1]])
            _, a, b = dist[0]
        else:
            a, b = spans[0]
        return Located("quote", fragment, a, b, normalize_space(self.clean[a:b]))

    def text_between(self, a: int, b: int) -> str:
        """The clean source between two offsets, whitespace normalized, labels removed."""
        return normalize_space(re.sub(r"\\label\{[^}]*\}", "", self.clean[a:b]))

    # -- queries the sync report uses -------------------------------------------------------

    def label_displays(self) -> list[Label]:
        """Labels of displays and floats (not headings, not labels on list items)."""
        return [lab for lab in self.labels if lab.kind in ("display", "float")]

    def box_containing(self, pos: int) -> Box | None:
        for b in self.boxes:
            if b.pos <= pos < b.end:
                return b
        return None

    def scope_event_sentences(self) -> list[tuple[int, int, list[str], str]]:
        """Sentences that cite an assumption or approximation id next to a word of ending or
        weakening ("revoke", "replace", "no longer", "break", "relax", in any inflection): a
        heuristic for a scope event the translation may have missed. Each is ``(start, end, ids,
        text)``; the text is the clean source (comments and notes blanked), whitespace normalized.
        Sentences inside a do-not-edit block are skipped. A sentence ends at a full stop followed
        by space (not after ``e.g.``, ``i.e.``, ``etc.``, ``cf.``, ``vs.``), at a blank line, and
        at the start or end of a display, a box, a list item or a heading."""
        out: list[tuple[int, int, list[str], str]] = []
        seen: set[int] = set()
        for cit in self.citations:
            if cit.pos in seen or self.in_do_not_edit(cit.pos):
                continue
            a, b = self._sentence_around(cit.pos)
            span = [c for c in self.citations if a <= c.pos < b]
            seen.update(c.pos for c in span)
            raw = self.clean[a:b]
            text = _CITE_CMD.sub(" ", raw)
            if not _SCOPE_WORDS.search(text):
                continue
            out.append((a, b, list(dict.fromkeys(c.id for c in span)), normalize_space(raw)))
        return out

    def _sentence_around(self, pos: int) -> tuple[int, int]:
        text = self.clean
        if self._sent_cache is None or self._sent_cache[0] is not text:
            # The sentence breaks are found once. A break is visible to a scan that stops at `pos`
            # when it ends by `pos`; a full stop also needs the whitespace after it, one more character.
            ends, visible = [], []
            for m in _SENT_BREAK.finditer(text):
                ends.append(m.end())
                visible.append(m.end() + (1 if m.group(0)[:1] in ".!?" else 0))
            self._sent_cache = (text, ends, visible)
        _, ends, visible = self._sent_cache
        k = bisect.bisect_right(visible, pos)
        a = ends[k - 1] if k else 0
        m = _SENT_BREAK.search(text, pos)
        b = m.start() + (1 if m.group(0)[:1] in ".!?" else 0) if m else len(text)
        return a, b

    def lead_in_citations(self, pos: int) -> list[Citation]:
        """Assumption and approximation ids cited in the text leading into ``pos``: after the
        previous display, float, heading or box before it."""
        start = 0
        for d in self.displays:
            if d.end <= pos:
                start = max(start, d.end)
        for h in self.headings:
            if h.head_end <= pos:
                start = max(start, h.head_end)
        for b in self.boxes:
            if b.end <= pos:
                start = max(start, b.end)
        return [c for c in self.citations if start <= c.pos < pos]


def _shorten(text: str, n: int = 80) -> str:
    text = normalize_space(text)
    return text if len(text) <= n else text[:n - 3] + "..."


def _anchor_parts(anchor: Any) -> tuple[str, str, str | None]:
    if isinstance(anchor, Mapping):
        d = parse_anchor(anchor)
        return d["kind"], d["value"], d.get("near")
    return anchor.kind, anchor.value, getattr(anchor, "near", None)


def parse_anchor(d: Mapping[str, Any]) -> dict[str, Any]:
    """An anchor written in a translation file (``{box: Large-Ne}``, ``{quote: '...', near:
    eq:x}``) as ``{"kind", "value", "near"?}``. Exactly one of the anchor kinds is allowed."""
    kinds = [k for k in ANCHOR_KINDS if k in d]
    extra = set(d) - set(ANCHOR_KINDS) - {"near"}
    if len(kinds) != 1 or extra:
        raise TexError(f"an anchor has exactly one of {list(ANCHOR_KINDS)} (and optionally `near`); "
                       f"got {dict(d)}")
    if "near" in d and kinds[0] != "quote":
        raise TexError("`near` is only for a quote anchor")
    out = {"kind": kinds[0], "value": str(d[kinds[0]])}
    if "near" in d:
        out["near"] = str(d["near"])
    return out


# ------------------------------------------------------------------------------------------
# The sync report (the findings; compile.sync produces them)
# ------------------------------------------------------------------------------------------

#: Finding kinds, in the order of section 5.3 of the design (``changed_statement``, ``reordered``
#: and ``possible_scope_event`` are the ones that follow a changing document and need the sync
#: lock, except the last), then two additions that make a translation unusable (an equation
#: outside the supported subset, a malformed entry).
FAIL_KINDS = ("stale_anchor", "changed_equation", "unknown_symbol", "unparsable_equation", "bad_entry",
              "unlowerable_claim")
WARN_KINDS = ("untranslated_box", "unclassified_display", "changed_statement")
NOTE_KINDS = ("missing_rests_on", "reordered", "possible_scope_event", "do_not_edit")
ALL_KINDS = ("stale_anchor", "untranslated_box", "unclassified_display", "changed_equation",
             "changed_statement", "unknown_symbol", "missing_rests_on", "reordered",
             "possible_scope_event", "do_not_edit", "unparsable_equation", "bad_entry",
             "unlowerable_claim")


@dataclass(frozen=True)
class Finding:
    kind: str
    subject: str                # the entry (id) or document item the finding is about
    message: str
    pos: int | None = None      # an offset in the .tex, when there is one
    line: int | None = None     # its line, for the human reader only

    @property
    def severity(self) -> str:
        return "error" if self.kind in FAIL_KINDS else "warning" if self.kind in WARN_KINDS else "note"

    def to_dict(self) -> dict[str, Any]:
        d = {"kind": self.kind, "severity": self.severity, "subject": self.subject,
             "message": self.message}
        if self.pos is not None:
            d["pos"] = self.pos
        if self.line is not None:
            d["line"] = self.line
        return d

    def __str__(self) -> str:
        where = f" (line {self.line})" if self.line else ""
        return f"{self.severity}: {self.kind}: {self.subject}: {self.message}{where}"


@dataclass
class SyncReport:
    """What fell out of step between the translation and the document."""

    findings: list[Finding] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)

    def of_kind(self, *kinds: str) -> list[Finding]:
        return [f for f in self.findings if f.kind in kinds]

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    def ok(self, strict: bool = False) -> bool:
        """No failing finding; with ``strict``, no coverage warning either."""
        return not self.errors and not (strict and self.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok(), "findings": [f.to_dict() for f in self.findings],
                "coverage": self.coverage}

    def format(self) -> str:
        """The report as text, grouped by kind in the order of the design."""
        lines: list[str] = []
        for kind in ALL_KINDS:
            group = self.of_kind(kind)
            if not group:
                continue
            lines.append(f"{kind} ({len(group)})")
            lines.extend(f"  {f.subject}: {f.message}" + (f" [line {f.line}]" if f.line else "")
                         for f in group)
        if self.coverage:
            c = self.coverage
            lines.append("coverage: " + ", ".join(f"{k}={v}" for k, v in c.items()))
        return "\n".join(lines) if lines else "in sync"
