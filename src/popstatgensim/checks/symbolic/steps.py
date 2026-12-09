"""Steps, displays, and the checker that verifies them.

A :class:`Step` is one relation ``lhs REL rhs`` with the document ids it cites. A
:class:`Display` is a multi-line chain (``g_i = A &= B \\via{...} \\\\ &= C \\via{...}``): its
first side, then per line the relations that line introduces and that line's ``\\via`` ids. Each
relation of a line becomes a step citing that line's ids; the display's own dependencies are the
union (the psgw convention).

Verdicts (:class:`StepResult`):

``verified``
    ``lhs - rhs`` normalizes to exactly zero under the cited premises and the definitions.
``failed``
    The residual is not zero. It is reported normalized and simplified, with the moments in it
    that no premise determined (``unresolved``: the step needs a premise it does not cite, or
    does not follow) and, when it can be evaluated, a synthetic point where it is nonzero.
``not_checkable``
    Outside what an algebraic check decides: an approximation or an inequality, a step whose
    input could not be read, a residual SymPy could not reduce although it vanishes at random
    points, a residual that holds an undecided case split, a rewriting that did not terminate,
    or a failure that may be due to cited ids the registry does not encode.

Definitions (``:=``) in a chain are premises, not steps: they are listed, not checked. An item
marked ``approximate`` (the psgw claim key) is not checkable whatever its relation. An item that
``restates`` others is checked like an identity, citing what it restates as well as its
``\\dependson``; when it verifies it needs no check of its own.

A verified step lists the definitions it used without a citation only when it does not close
without them (definitions unfold eagerly, so a step may unfold one it does not need).

Warnings (the user's ruling of 2026-12-07): a cited id that the check did not need ("cited but
not needed": over-citation, and the first sign of a restated item), and a cited id the registry
does not encode. A display warns per line, from the ids no step of that line needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import sympy as sp

from .normal import (Normalizer, RewriteLimit, numeric_probe, simplify_residual,
                     unresolved_moments)
from .premises import Registry

__all__ = ["Step", "Line", "Display", "StepResult", "DisplayResult", "Checker",
           "CHECKED_RELATIONS", "DEFINING_RELATIONS", "STATUSES"]

STATUSES = ("verified", "failed", "not_checkable")
CHECKED_RELATIONS = ("=", "≡")
DEFINING_RELATIONS = (":=",)
_RELATION_NAMES = {"=": "=", ":=": ":=", "approx": "≈", "≈": "≈", "<": "<", "<=": "≤",
                   ">": ">", ">=": "≥", "!=": "≠", "->": "→"}


def _text(x: sp.Basic | None) -> str | None:
    return None if x is None else str(x)


@dataclass(frozen=True)
class Step:
    """One relation to check.

    ``lhs`` or ``rhs`` may be None when the input layer could not read that side; ``problem``
    then says why, and the step is not checkable.
    """
    id: str
    lhs: sp.Basic | None
    rhs: sp.Basic | None
    relation: str = "="
    cites: tuple[str, ...] = ()
    tex: str = ""
    problem: str = ""
    line: int = 0
    approximate: bool = False
    restates: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "cites", tuple(dict.fromkeys(tuple(self.cites) +
                                                              tuple(self.restates))))
        object.__setattr__(self, "restates", tuple(self.restates))


@dataclass(frozen=True)
class Line:
    """One line of a display: the relations it introduces, ``((rel, rhs), ...)``, and its
    ``\\via`` ids."""
    relations: tuple[tuple[str, sp.Basic | None], ...]
    via: tuple[str, ...] = ()
    tex: str = ""
    problems: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "relations", tuple(tuple(r) for r in self.relations))
        object.__setattr__(self, "via", tuple(self.via))


@dataclass(frozen=True)
class Display:
    """A chain over one or more lines. ``start`` is its first side."""
    id: str
    start: sp.Basic | None
    lines: tuple[Line, ...]
    dependson: tuple[str, ...] = ()
    start_problem: str = ""
    approximate: bool = False
    restates: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "lines", tuple(self.lines))
        object.__setattr__(self, "dependson", tuple(self.dependson))
        object.__setattr__(self, "restates", tuple(self.restates))

    @property
    def via(self) -> tuple[str, ...]:
        """The union of the lines' ``\\via`` ids, in order of first use."""
        out: list[str] = []
        for line in self.lines:
            out += [v for v in line.via if v not in out]
        return tuple(out)

    def steps(self) -> tuple[list[Step], list[tuple[str, sp.Basic, sp.Basic]]]:
        """The steps to check, and the definitions (``(id, lhs, rhs)``) the chain states."""
        steps: list[Step] = []
        definitions = []
        left, left_problem = self.start, self.start_problem
        for n, line in enumerate(self.lines, 1):
            for j, (rel, right) in enumerate(line.relations, 1):
                sid = f"{self.id}/{n}" if len(line.relations) == 1 else f"{self.id}/{n}.{j}"
                problem = left_problem or (line.problems[j - 1] if j - 1 < len(line.problems)
                                           else "")
                if rel in DEFINING_RELATIONS and left is not None and right is not None:
                    definitions.append((sid, left, right))
                else:
                    steps.append(Step(sid, left, right, rel, line.via, line.tex, problem, n,
                                      self.approximate, self.restates))
                left = right
                left_problem = line.problems[j - 1] if j - 1 < len(line.problems) else ""
        return steps, definitions


@dataclass(frozen=True)
class StepResult:
    step: Step
    status: str
    reason: str = ""
    residual: sp.Basic | None = None
    residual_unfolded: sp.Basic | None = None
    unresolved: tuple[sp.Basic, ...] = ()
    used: tuple[str, ...] = ()
    implicit: tuple[str, ...] = ()
    unused: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    counterexample: dict | None = None

    @property
    def ok(self) -> bool:
        return self.status == "verified"

    @property
    def warnings(self) -> tuple[str, ...]:
        """Over-citation and unencoded citations. For a step of a display, over-citation is
        judged per line (:attr:`DisplayResult.warnings`), so it is not repeated here."""
        out = []
        if self.step.line == 0 and self.status == "verified":
            out += [f"cited but not needed: {u}" for u in self.unused]
        out += [f"cited but not encoded: {m}" for m in self.missing]
        return tuple(out)

    def to_dict(self, latex: Callable[[sp.Basic], str] | None = None) -> dict[str, Any]:
        """A JSON-ready record of the result; ``latex`` (e.g. ``Vocabulary.latex``) adds the
        LaTeX of the sides and the residual."""
        s = self.step
        out: dict[str, Any] = {
            "id": s.id, "status": self.status, "reason": self.reason,
            "relation": s.relation, "cites": list(s.cites), "tex": s.tex,
            "lhs": _text(s.lhs), "rhs": _text(s.rhs), "residual": _text(self.residual),
            "residual_unfolded": _text(self.residual_unfolded),
            "unresolved": [str(u) for u in self.unresolved],
            "used": list(self.used), "implicit": list(self.implicit),
            "unused": list(self.unused), "missing": list(self.missing),
            "restates": list(s.restates), "warnings": list(self.warnings),
            "counterexample": self.counterexample,
        }
        if latex is not None:
            for key, value in (("lhs", s.lhs), ("rhs", s.rhs), ("residual", self.residual)):
                out[f"{key}_latex"] = latex(value) if value is not None else None
        return out

    def summary(self, show_unused: bool = True) -> str:
        """A short readable report: verdict, the step, and what it rests on or why it fails."""
        s = self.step
        rel = _RELATION_NAMES.get(s.relation, s.relation)
        head = f"[{self.status}] {s.id}: {s.lhs} {rel} {s.rhs}"
        lines = [head]
        if self.reason:
            lines.append(f"    {self.reason}")
        if self.status == "failed" and self.residual is not None:
            lines.append(f"    residual (lhs - rhs): {self.residual}")
            if self.residual_unfolded is not None and self.residual_unfolded != self.residual:
                lines.append(f"    with every definition unfolded: {self.residual_unfolded}")
        if self.unresolved:
            lines.append("    moments no premise determines: "
                         + ", ".join(map(str, self.unresolved)))
        if self.counterexample and self.counterexample["point"]:
            point, value = self.counterexample["point"], self.counterexample["value"]
            pts = ", ".join(f"{k} = {v:.3g}" for k, v in point.items())
            lines.append(f"    nonzero at the synthetic point {pts}: residual = {value:.4g}")
        if self.used:
            lines.append("    used: " + ", ".join(self.used))
        if self.implicit:
            lines.append("    definitions used without a citation: " + ", ".join(self.implicit))
        if s.restates and self.status == "verified":
            lines.append("    restates " + ", ".join(s.restates)
                         + ": follows from them, needs no check of its own")
        warnings = self.warnings if show_unused else tuple(
            w for w in self.warnings if not w.startswith("cited but not needed"))
        lines += [f"    warning: {w}" for w in warnings]
        return "\n".join(lines)


@dataclass(frozen=True)
class DisplayResult:
    display: Display
    steps: tuple[StepResult, ...]
    definitions: tuple[tuple[str, sp.Basic, sp.Basic], ...] = ()

    @property
    def status(self) -> str:
        """``verified`` when every step is (then the whole chain holds by transitivity),
        ``failed`` when any step failed, else ``not_checkable``."""
        statuses = {r.status for r in self.steps}
        if not statuses or statuses == {"verified"}:
            return "verified"
        if "failed" in statuses:
            return "failed"
        return "not_checkable"

    @property
    def ok(self) -> bool:
        return self.status == "verified"

    @property
    def unused_via(self) -> dict[int, tuple[str, ...]]:
        """Per line: the ``\\via`` ids no step of that line needed."""
        out = {}
        for n, line in enumerate(self.display.lines, 1):
            mine = [r for r in self.steps if r.step.line == n]
            if not mine or any(r.status != "verified" for r in mine):
                continue
            used = set().union(*(r.used for r in mine))
            unused = tuple(v for v in line.via if v not in used and
                           all(v in r.unused for r in mine))
            if unused:
                out[n] = unused
        return out

    @property
    def warnings(self) -> tuple[str, ...]:
        out = [f"line {line}: cited but not needed: {i}"
               for line, ids in self.unused_via.items() for i in ids]
        missing = dict.fromkeys(m for r in self.steps for m in r.missing)
        return tuple(out + [f"cited but not encoded: {m}" for m in missing])

    def to_dict(self, latex: Callable[[sp.Basic], str] | None = None) -> dict[str, Any]:
        return {"id": self.display.id, "status": self.status,
                "via": list(self.display.via), "warnings": list(self.warnings),
                "definitions": [{"id": i, "lhs": str(l), "rhs": str(r)}
                                for i, l, r in self.definitions],
                "unused_via": {str(k): list(v) for k, v in self.unused_via.items()},
                "steps": [r.to_dict(latex) for r in self.steps]}

    def summary(self) -> str:
        n = len(self.steps)
        out = [f"[{self.status}] {self.display.id} ({n} step{'s' if n != 1 else ''})"]
        for sid, lhs, rhs in self.definitions:
            out.append(f"  [definition] {sid}: {lhs} := {rhs}")
        out += ["  " + r.summary(show_unused=False).replace("\n", "\n  ") for r in self.steps]
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


def _reducible(power: sp.Pow, norm: Normalizer) -> bool:
    """Whether ``power`` is an integer power above 1 of a variable with a finite domain."""
    if not (power.exp.is_Integer and power.exp > 1):
        return False
    fam = norm.vocab.family_of(power.base)
    return fam is not None and fam.name in norm.domains


def _undecidable_cases(residual: sp.Basic, registry: Registry) -> bool:
    """Whether ``residual`` holds a piecewise expression with a condition on a variable whose
    family has no finite domain in the whole registry (so citing more could not reduce it)."""
    finite = {name for name, d in registry.domains().items() if d.finite}
    for pw in residual.atoms(sp.Piecewise):
        for _, cond in pw.args:
            for leaf in cond.atoms(sp.Indexed, sp.Symbol):
                fam = registry.vocab.family_of(leaf)
                if fam is not None and fam.name not in finite:
                    return True
    return False


@dataclass
class Checker:
    """Checks steps and displays against a :class:`Registry`.

    Parameters
    ----------
    registry : Registry
    probe : bool
        Run the numeric spot check on nonzero residuals (default true).
    """

    registry: Registry
    probe: bool = True
    max_steps: int = 20_000

    def check_step(self, step: Step) -> StepResult:
        reg = self.registry
        cited, missing = reg.resolve(step.cites)
        if step.problem or step.lhs is None or step.rhs is None:
            return StepResult(step, "not_checkable",
                              f"input not readable: {step.problem or 'a side is missing'}",
                              missing=tuple(missing))
        if step.approximate:
            return StepResult(step, "not_checkable", "an approximation (approximate = true): "
                              "outside an algebraic check", missing=tuple(missing))
        if step.relation in DEFINING_RELATIONS:
            return StepResult(step, "not_checkable", "a definition is a premise, not a step",
                              missing=tuple(missing))
        if step.relation not in CHECKED_RELATIONS:
            rel = _RELATION_NAMES.get(step.relation, step.relation)
            return StepResult(step, "not_checkable",
                              f"relation {rel!r}: approximations, inequalities and limits are "
                              "outside an algebraic check", missing=tuple(missing))
        cited_ids = {p.id for p in cited}
        premises = cited + [p for p in reg.definitions() if p.id not in cited_ids]
        try:
            full, residual, norm = self._residual(step, premises)
            shown = residual
            if residual != 0:
                # The same step without the uncited definitions: its residual is often the
                # readable one (folded symbols), and it can close where eager unfolding did not.
                _, folded, norm_cited = self._residual(step, cited)
                if folded == 0:
                    residual, shown, norm = folded, folded, norm_cited
                elif sp.count_ops(folded) < sp.count_ops(residual):
                    shown = folded
            elif set(norm.used) - cited_ids:
                # It closed using uncited definitions, which unfold eagerly whether needed or
                # not: report them only when the step does not close without them.
                _, folded, norm_cited = self._residual(step, cited)
                if folded == 0:
                    norm = norm_cited
        except (RewriteLimit, RecursionError) as err:
            return StepResult(step, "not_checkable", f"rewriting did not terminate: {err}",
                              missing=tuple(missing))
        common = dict(**self._usage(step.cites, set(norm.used)), missing=tuple(missing))
        if residual == 0:
            return StepResult(step, "verified", residual=sp.S.Zero, **common)
        unresolved = tuple(unresolved_moments(residual))
        counterexample = None
        if self.probe and not unresolved and not residual.is_Number:
            values = numeric_probe(residual, reg.vocab, reg.domains())
            if values:
                bad = [(p, v) for p, v in values if abs(v) > 1e-9]
                if not bad:
                    return StepResult(step, "not_checkable",
                                      "SymPy did not reduce the residual to zero, but it "
                                      f"vanishes at {len(values)} random points",
                                      residual=shown, residual_unfolded=residual, **common)
                counterexample = {"point": bad[0][0], "value": bad[0][1]}
        extra = dict(residual=shown, residual_unfolded=residual, unresolved=unresolved, **common)
        if missing:
            return StepResult(step, "not_checkable",
                              "the residual is not zero, and the step cites ids the registry "
                              "does not encode", **extra)
        if _undecidable_cases(residual, reg):
            # a cases split whose conditions compare variables with no finite domain anywhere in
            # the document (which founder allele two alleles copy, not their values): no premise
            # could reduce it, so the step is outside the algebra rather than wrong
            return StepResult(step, "not_checkable",
                              "the residual holds a case split (cases) on variables without a "
                              "finite domain, which the algebra does not decide", **extra)
        if unresolved:
            reason = ("does not follow from the cited premises: the residual involves moments "
                      "none of them determines")
        elif residual.is_Number:
            reason = "the residual is a nonzero constant"
        else:
            reason = "the residual is a nonzero expression"
        return StepResult(step, "failed", reason, counterexample=counterexample, **extra)

    def _residual(self, step: Step, premises) -> tuple[sp.Basic, sp.Basic, Normalizer]:
        norm = Normalizer(self.registry.vocab, premises, self.max_steps)
        raw = norm.nf(step.lhs - step.rhs)
        if norm.domains:
            # a power of a sum ((a - b)^2) hides the powers a finite domain reduces: expand and
            # normalize again when expanding exposes one
            expanded = sp.expand(raw)
            if expanded != raw and any(_reducible(p, norm) for p in expanded.atoms(sp.Pow)):
                raw = norm.nf(expanded)
        return raw, simplify_residual(raw), norm

    def _usage(self, cites: Sequence[str], used: set[str]) -> dict[str, tuple[str, ...]]:
        """Usage in the step's own words: cited ids (aliases as cited) used or not, and the
        premises used without a citation (always definitions)."""
        used_cited, unused, covered = [], [], set()
        for c in dict.fromkeys(cites):
            targets = self.registry.canonical([c])
            if not targets:
                continue
            covered |= targets
            (used_cited if targets & used else unused).append(c)
        return dict(used=tuple(used_cited), unused=tuple(unused),
                    implicit=tuple(sorted(used - covered)))

    def check_display(self, display: Display) -> DisplayResult:
        steps, definitions = display.steps()
        return DisplayResult(display, tuple(self.check_step(s) for s in steps),
                             tuple(definitions))

    def check(self, item: Step | Display) -> StepResult | DisplayResult:
        return self.check_display(item) if isinstance(item, Display) else self.check_step(item)

    def check_all(self, items: Iterable[Step | Display]) -> list[StepResult | DisplayResult]:
        return [self.check(i) for i in items]
