"""Profile cards: what a profile is, what it answers to, and which statements hold in it.

``profiles.statements(ref)`` computes the statements of a profile (design section 4.4: computed,
never typed): the population predicates of `checks.predicates` on the population profile's
complete spec, the sampling predicates of `checks.sampling` read off the ascertainment profile's
design, and, for a simulation profile, the joint ones on the pair. ``profiles.card(ref)`` is the
card: a short markdown page with the profile's parts, targets, fit summary and statements.

The statements are read at the version's own values: free parameters take their defaults, and a
free parameter without a default takes the family's ``card_use`` value (for example the null's
size), which the card names. A population is read from its spec at its fitted size (or 1,000 per
generation) with its default slots, so trait statements cover the traits of the default
``traits`` slot only.

Cards show aggregates only: parameter names, statement verdicts and the paths that decide them,
and target values; never individual-level data.
"""

from __future__ import annotations

from typing import Any

from .base import AscertainmentProfile, PopulationProfile, Profile, SimulationProfile
from .refs import ProfileError, Ref
from .targets import TargetSet

__all__ = ["POPULATION_STATEMENTS", "card", "statements", "fit_summary"]

#: Population statements a card lists (registered predicates of `checks.predicates`).
POPULATION_STATEMENTS = ("mating.is_random", "mating.no_assortment", "mating.no_selection",
                         "structure.panmictic", "structure.no_migration_between_differing_demes",
                         "founders.independent_alleles", "genome.is_unlinked",
                         "genome.no_interference")
#: The size a population is read at when its version states no fitted size.
READ_SIZE = 1000
_COHORT = "cohort"


def _get(ref):
    if isinstance(ref, (Profile, TargetSet)):
        return ref
    from . import registry

    return registry().get(Ref.parse(ref) if isinstance(ref, str) else ref)


def _profile(ref) -> Profile:
    p = _get(ref)
    if not isinstance(p, Profile):
        raise ProfileError(f"{p.ref}: only population, ascertainment and simulation profiles "
                           "have statements")
    return p


def _population_spec(P: PopulationProfile) -> tuple[dict, int]:
    n = int(P.size.fitted_at[0]) if P.size.fitted_at else READ_SIZE
    return P.spec(n, seed=0).to_dict(), n


def _design(A: AscertainmentProfile, facts=None) -> tuple[dict, dict]:
    """(design dict, use parameters filled in for reading it)."""
    try:
        return A.design(facts).to_dict(), {}
    except ProfileError:
        fill = {k: v for k, v in getattr(A._family_cls, "card_use", {}).items()
                if k in A.free and k not in A.use}
        if not fill:
            raise
    return A.modify(**fill).design(facts).to_dict(), fill


def _evaluate(names, study, **args) -> dict[str, Any]:
    from ..checks import predicates as _pred      # lazy: the simulator does not import checks

    out = {}
    for n in names:
        try:
            out[n] = _pred.evaluate({"named": n, "args": dict(args)} if args else {"named": n},
                                    study)
        except _pred.PredicateError as e:
            out[n] = _pred.Outcome(_pred.Verdict.NOT_APPLICABLE,
                                   [{"path": "", "value": None, "reason": str(e)}])
    return out


def statements(ref) -> dict[str, Any]:
    """The statements of a profile (a reference or a profile object): a dict with ``ref``,
    ``kind``, ``population``, ``ascertainment`` and ``joint`` (each ``{predicate: Outcome}``, empty
    where the kind has no such side), ``use`` (parameters filled in to read the design) and
    ``read_at`` (the size per generation the population spec was read at)."""
    from ..checks.sampling import ASCERTAINMENT_STATEMENTS, JOINT_STATEMENTS

    p = _profile(ref)
    out: dict[str, Any] = {"ref": p.label, "kind": p.kind, "population": {},
                           "ascertainment": {}, "joint": {}, "use": {}, "read_at": None}
    P = p.population_profile if isinstance(p, SimulationProfile) else \
        p if isinstance(p, PopulationProfile) else None
    A = p.ascertainment_profile if isinstance(p, SimulationProfile) else \
        p if isinstance(p, AscertainmentProfile) else None
    if P is None and A is None:
        raise ProfileError(f"{p.label}: only population, ascertainment and simulation profiles "
                           "have statements")
    pop = {}
    if P is not None:
        pop, out["read_at"] = _population_spec(P)
        out["population"] = _evaluate(POPULATION_STATEMENTS, pop)
    if A is not None:
        design, out["use"] = _design(A, P.provides if P is not None else None)
        alone = {"population": {}, "cohorts": {_COHORT: {"ascertain": design}}}
        out["ascertainment"] = _evaluate(ASCERTAINMENT_STATEMENTS, alone)
        if P is not None:
            study = {"population": pop, "cohorts": {_COHORT: {"ascertain": design}}}
            out["joint"] = _evaluate(JOINT_STATEMENTS, study)
    return out


def fit_summary(profile: Profile) -> list[str] | None:
    """Markdown lines summarizing the profile's fit record, or None when it has none: how and
    when it was fitted, the fitted knobs, and for each current result how many of its targeted
    quantities land within 10% and 25% of the target. Superseded results are listed by name
    only. The full tables are generated from the record (`profiles.fit_tables`)."""
    from .base import SimulationProfile

    if not isinstance(profile, SimulationProfile):
        return None
    rec = profile.fit_record()
    if rec is None:
        return None
    doc = rec.doc
    out = [f"Record `{profile.fit}` ({doc.get('how', 'fit_driver')}, {doc.get('date', 'undated')})."]
    knobs = [k for k in rec.knobs if k["level"] in ("inner", "outer", "secant")]
    if knobs:
        out += ["", "| knob | owner | level | value |", "|---|---|---|---|"]
        out += [f"| `{k['name']}` | {k['owner']} | {k['level']} | {_cell(k.get('value'))} |"
                for k in knobs]
    current = [r for r in rec.results if not str(r.get("fit", "")).startswith("superseded")]
    old = [r["name"] for r in rec.results if r not in current]
    if current:
        out += ["", "| result | targeted | within 10% | within 25% |", "|---|---|---|---|"]
    for r in current:
        ratios = []
        for row in r.get("rows", ()):
            ratio = row.get("ratio")
            if ratio is None and isinstance(row.get("target"), (int, float)) \
                    and isinstance(row.get("achieved"), (int, float)) and row["target"]:
                ratio = row["achieved"] / row["target"]
            if isinstance(ratio, (int, float)):
                ratios.append(abs(ratio - 1))
        n = len(ratios)
        out.append(f"| `{r['name']}`: {_cell(r.get('description', ''))} | {n} | "
                   f"{sum(x <= 0.10 for x in ratios)} | {sum(x <= 0.25 for x in ratios)} |")
    if old:
        out += ["", "Superseded results kept for comparison: " + ", ".join(f"`{n}`" for n in old) + "."]
    return out


def _cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


# --------------------------------------------------------------------------------------------
# The card
# --------------------------------------------------------------------------------------------

_MARK = {"holds": "holds", "by_construction": "holds (by construction)", "violated": "violated",
         "not_applicable": "n/a"}


def _mark(o) -> str:
    """The verdict column: a value outcome (``ascertainment.relatedness``) shows its value."""
    if getattr(o, "value", None) is not None:
        return o.value.replace("_", " ")
    return _MARK.get(o.verdict.value, o.verdict.value)


def _why(o) -> str:
    if o.holds:
        return ""
    seen, parts = set(), []
    for b in o.because:
        r = b.get("reason", "")
        where = b.get("path", "").replace(f"cohorts.{_COHORT}.ascertain.", "")
        what = b.get("value")
        txt = (f"{what}: " if isinstance(what, str) and what else "") + r
        if txt in seen:
            continue
        seen.add(txt)
        parts.append(txt + (f" `{where}`" if where else ""))
    shown = "; ".join(parts[:3])
    return shown + (f"; and {len(parts) - 3} more" if len(parts) > 3 else "")


def _table(outcomes: dict) -> list[str]:
    lines = ["| statement | verdict | why |", "|---|---|---|"]
    for name, o in outcomes.items():
        lines.append(f"| `{name}` | {_mark(o)} | "
                     f"{_why(o).replace('|', '/')} |")
    return lines


def _targets(p: Profile) -> list[str]:
    if not p.targets:
        return ["None."]
    from . import registry

    lines = []
    for t in p.targets:
        try:
            ts = registry().targets(t)
        except ProfileError as e:
            lines.append(f"- `{t}`: unavailable ({e})")
            continue
        fit = sum(1 for e in ts.entries if e.use == "fit")
        lines.append(f"- `{t}`: {len(ts.entries)} entries ({fit} fitted, "
                     f"{len(ts.entries) - fit} checked). {ts.description}".rstrip())
    return lines


def _params(prof) -> str:
    fixed = sorted(prof.fixed)
    free = list(prof.free)
    return (f"fixed: {', '.join(f'`{k}`' for k in fixed) or 'none'}; "
            f"free: {', '.join(f'`{k}`' for k in free) or 'none'}")


def _yield_table(p: SimulationProfile) -> list[str]:
    """The per-generation yields and the cohort's split across generations (section 2.3)."""
    fitted = p.population_profile.size.fitted_at
    n = int(fitted[0]) if fitted else 100_000
    rel = p.relative_sizes(n) or {}
    split = p.cohort_split(n)
    se = p.generation_yields_info.get("se", {})
    lines = ["", "Per-generation yields (generation counted from the latest, 0; size relative "
             f"to the latest at {n:,} in the latest generation; the latest generation's size is "
             "n_cohort / sum of relative size x yield):", "",
             "| generation | yield | SE | relative size | share of the cohort |",
             "|---|---|---|---|---|"]
    for g, y in p.generation_yields.items():
        s = f"{se[g]:.2g}" if g in se else ""
        lines.append(f"| {g} | {y:.4g} | {s} | {rel.get(g, 1.0):.3f} | {split[g]:.3f} |")
    m = p.generation_yields_info.get("measured")
    if m:
        lines += ["", "Measured: " + "; ".join(f"{k}: {v}" for k, v in m.items()
                                              if isinstance(v, (str, int, float)))]
    return lines


def _head(p: Profile) -> list[str]:
    lines = [f"# `{p.label}`", ""]
    if p.description:
        lines += [p.description, ""]
    lines.append(f"- status: {p.status}; digest: `{p.digest[:16]}`")
    return lines


def _target_card(ts: TargetSet) -> str:
    lines = [f"# `{ts.ref}`", ""] + ([ts.description, ""] if ts.description else [])
    lines += [f"- status: {ts.status}; {len(ts.entries)} entries (aggregates)", "",
              "| entry | statistic | key | value | use | level |", "|---|---|---|---|---|---|"]
    for e in ts.entries:
        v = e.value if isinstance(e.value, (int, float, str)) else type(e.value).__name__
        lines.append(f"| {e.name} | {e.statistic} | {e.key or ''} | {v} | {e.use} | {e.level} |")
    return "\n".join(lines) + "\n"


def card(ref) -> str:
    """The card of a profile (a kind-qualified reference or a profile object), as markdown: what
    it is, its parts and parameters, its targets and fit, and its statements (`statements`). A
    target set's card lists its entries."""
    p = _get(ref)
    if isinstance(p, TargetSet):
        return _target_card(p)
    st = statements(p)
    lines = _head(p)
    if isinstance(p, SimulationProfile):
        P, A = p.population_profile, p.ascertainment_profile
        lines += [f"- population: `{P.label}` ({P.family_name}); ascertainment: `{A.label}` "
                  f"({A.family_name})"]
        if p.generation_yields is None:
            lines.append(f"- cohort yield: {p.cohort_yield:g} members per person of a "
                         f"generation; export layout: {p.export_layout or 'none'}")
        else:
            lines += [f"- cohort yield: {p.cohort_yield:.4g} members per person of the latest "
                      "generation (derived from the per-generation yields and the population's "
                      f"size trajectory); export layout: {p.export_layout or 'none'}"]
            lines += _yield_table(p)
    elif isinstance(p, PopulationProfile):
        lines += [f"- family: `{p.family_name}` (behavior {p.behavior}); {_params(p)}",
                  f"- slots: {', '.join(f'`{k}`' for k in p.slots) or 'none'}",
                  f"- provides: {', '.join(f'`{k}`' for k in p.provides) or 'nothing stated'}",
                  f"- size: fitted at {', '.join(f'{n:,}' for n in p.size.fitted_at) or 'none'}"
                  + (f"; valid {p.size.valid[0]:,}-{p.size.valid[1]:,} per generation"
                     if p.size.valid else "")]
    else:
        lines += [f"- family: `{p.family_name}` (behavior {p.behavior}); {_params(p)}",
                  f"- requires: {', '.join(f'`{k}`' for k in p.requires) or 'nothing'}",
                  f"- fitted on: `{p.fitted_on}`" if p.fitted_on else "- fitted on: nothing "
                  "(a generic profile)"]
    if p.overrides:
        lines.append(f"- overrides: {', '.join(sorted(p.overrides))} (the fit does not vouch "
                     "for them)")
    lines += ["", "## Targets", ""] + _targets(p)
    if isinstance(p, SimulationProfile) or p.targets:
        fit = fit_summary(p)
        lines += ["", "## Fit", ""] + (fit if fit else ["No fit record yet."])
    lines += ["", "## Statements", "",
              "Computed from the specification (names provisional, D-0120). `holds`: guaranteed "
              "by construction; `violated`: not guaranteed. `ascertainment.relatedness` shows "
              "its value against uniform sampling: at random, enriched or depleted."]
    if st["use"]:
        lines.append("Read with " + ", ".join(f"`{k}={v!r}`" for k, v in st["use"].items())
                     + " (free parameters without a default; the verdicts do not depend on "
                       "their values).")
    if st["population"]:
        lines += ["", "### Population", "",
                  f"Read from the complete spec at {st['read_at']:,} per generation, default slots.",
                  ""]
        lines += _table(st["population"])
    if st["ascertainment"]:
        lines += ["", "### Ascertainment (the design alone, on any population)", ""]
        lines += _table(st["ascertainment"])
    if st["joint"]:
        lines += ["", "### Joint (the design on this population)", ""]
        lines += _table(st["joint"])
    if st["ascertainment"] or st["joint"]:
        from ..checks.sampling import STATEMENTS

        lines += ["", "The sampling statements:", ""]
        lines += [f"- `{k}`: {v}" for k, v in STATEMENTS.items()]
    return "\n".join(lines) + "\n"
