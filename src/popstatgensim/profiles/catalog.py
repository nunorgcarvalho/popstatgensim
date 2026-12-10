"""Text views of the registry: the profile list, one profile's summary, and the catalog page.

* `list_markdown(rows)`: the table of `Registry.list` (``python -m popstatgensim profiles list``);
* `summary(obj)`: one profile or target set as markdown (``profiles show REF``). It is the one
  place that decides what a profile's page shows, so the profile card (P6: statements read off by
  the predicates, targets against achieved from the fit record) replaces its body and every view
  follows;
* `catalog_markdown(registry)`: ``docs/profiles/catalog.md``, every listed profile and target set
  with its summary (``profiles catalog -o docs/profiles/catalog.md``). The page is generated; a
  test checks that the checked-in page is current.
"""

from __future__ import annotations

import json
from typing import Any

from .refs import KINDS

__all__ = ["list_markdown", "summary", "catalog_markdown", "CATALOG_PATH"]

#: Where the catalog page lives, relative to the repository root.
CATALOG_PATH = "docs/profiles/catalog.md"

#: A mapping or list with more entries than this is shown by its size.
_LONG = 8


def _value(v: Any) -> str:
    """A parameter value in one short line: long mappings and lists by their size."""
    if isinstance(v, dict) and len(v) > _LONG:
        return f"({len(v)} entries: {', '.join(list(map(str, v))[:3])}, ...)"
    if isinstance(v, (list, tuple)) and len(v) > _LONG:
        return f"({len(v)} values: {json.dumps(list(v)[:3])[1:-1]}, ...)"
    text = json.dumps(v, sort_keys=True, default=str)
    return text if len(text) <= 120 else text[:117] + "..."


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def list_markdown(rows: list[dict]) -> str:
    """The rows of `Registry.list` as a markdown table: reference, versions with their status, and
    the default version."""
    lines = ["| profile | versions | default |", "|---|---|---|"]
    for r in rows:
        vs = ", ".join(f"@{v} ({r['status'][v]})" for v in r["versions"])
        d = "" if r["default"] is None else f"@{r['default']}"
        lines.append(f"| `{r['kind']}:{r['name']}` | {vs} | {d} |")
    return "\n".join(lines)


def _kv_table(d: dict, head=("parameter", "value")) -> list[str]:
    if not d:
        return ["none"]
    out = [f"| {head[0]} | {head[1]} |", "|---|---|"]
    out += [f"| `{k}` | {_cell(_value(v))} |" for k, v in d.items()]
    return out


def _free_defaults(p) -> dict[str, str]:
    """The free parameters of a family profile and their defaults (``required`` when none)."""
    import dataclasses

    from ..core.spec import _to_json

    out = {}
    for f in dataclasses.fields(p._family_cls):
        if f.name not in p.free:
            continue
        if f.default is not dataclasses.MISSING:
            out[f.name] = _value(_to_json(f.default, f.name))
        elif f.default_factory is not dataclasses.MISSING:
            out[f.name] = _value(_to_json(f.default_factory(), f.name))
        else:
            out[f.name] = "required"
    return dict(sorted(out.items()))


def _profile_summary(p) -> list[str]:
    from .base import AscertainmentProfile, PopulationProfile, SimulationProfile

    out = [f"### `{p.label}`", "", p.description or "(no description)", ""]
    facts = [f"status: {p.status}", f"digest: `{p.digest[:12]}`"]
    if isinstance(p, (PopulationProfile, AscertainmentProfile)):
        facts.insert(0, f"family: `{p.family_name}` (behavior {p.behavior})")
    out += ["- " + "; ".join(facts)]
    if p.targets:
        out.append("- targets: " + ", ".join(f"`{t}`" for t in p.targets))
    if isinstance(p, SimulationProfile):
        out += [f"- population: `{p.population_profile.label}`",
                f"- ascertainment: `{p.ascertainment_profile.label}`",
                f"- cohort yield: {p.cohort_yield} (cohort members per person of a generation)",
                f"- export layout: {p.export_layout or 'none'}",
                f"- fit record: {p.fit or 'none'}"]
        if p.part_overrides:
            out.append(f"- overrides of the parts: `{_value(p.part_overrides)}`")
        return out
    if isinstance(p, AscertainmentProfile) and p.fitted_on is not None:
        out.append(f"- fitted on: `{p.fitted_on}`")
    if isinstance(p, PopulationProfile):
        size = p.size
        bits = [f"unit {size.unit}"]
        if size.fitted_at:
            bits.append("fitted at " + ", ".join(map(str, size.fitted_at)))
        if size.valid is not None:
            bits.append(f"valid {size.valid[0]}-{size.valid[1]}")
        out.append("- size: " + "; ".join(bits))
    fixed = {k: v for k, v in p._values().items() if k in p.fixed}
    out += ["", "Fixed parameters:", ""] + _kv_table(fixed)
    out += ["", "Free parameters (given at use; default): "
            + (", ".join(f"`{k}` ({d})" for k, d in _free_defaults(p).items()) or "none")]
    if isinstance(p, PopulationProfile):
        slots = {k: (s.default if not s.fit_relevant else
                     {"default": s.default, "fit_relevant": list(s.fit_relevant)})
                 for k, s in p.slots.items()}
        out += ["", "Slots:", ""] + _kv_table(slots, ("slot", "default"))
        out += ["", "Provides:", ""] + _kv_table(p.provides, ("feature", "provided"))
    else:
        out += ["", "Requires:", ""] + _kv_table(p.requires, ("feature", "required"))
    return out


def _targets_summary(t) -> list[str]:
    out = [f"### `{t.ref}`", "", t.description or "(no description)", "",
           f"- status: {t.status}; {len(t)} entries", "",
           "| target | statistic | value | level | use |", "|---|---|---|---|---|"]
    for e in t:
        stat = e.statistic + (f"[{e.key}]" if e.key else "")
        out.append(f"| `{e.name}` | `{stat}` | {_cell(_value(e.value))} | {e.level} | {e.use} |")
    return out


def summary(obj) -> str:
    """One profile (or target set) as markdown: what it is, its parameters and slots, what it
    provides or requires, its targets and parts. The profile card (P6) replaces this function's
    body; callers (``profiles show``, the catalog page) only call it."""
    from .targets import TargetSet

    lines = _targets_summary(obj) if isinstance(obj, TargetSet) else _profile_summary(obj)
    return "\n".join(lines) + "\n"


def catalog_markdown(registry=None) -> str:
    """The catalog page (``docs/profiles/catalog.md``): the list, then every listed version's
    summary, by kind. Retired versions are left out."""
    from . import registry as default_registry

    reg = registry if registry is not None else default_registry()
    out = ["# Profile catalog", "",
           "Generated by `python -m popstatgensim profiles catalog -o docs/profiles/catalog.md` "
           "from the package's registry; do not edit by hand. How to write a profile: "
           "`authoring.md`; the design: `../architecture/profiles_design.md`.", "",
           list_markdown(reg.list()), ""]
    titles = {"population": "Population profiles", "ascertainment": "Ascertainment profiles",
              "simulation": "Simulation profiles", "targets": "Target sets"}
    for kind in KINDS:
        rows = reg.list(kind)
        if not rows:
            continue
        out += [f"## {titles[kind]}", ""]
        for r in rows:
            for v in r["versions"]:
                out += [summary(reg.get(f"{kind}:{r['name']}@{v}")).rstrip("\n"), ""]
    return "\n".join(out).rstrip("\n") + "\n"
