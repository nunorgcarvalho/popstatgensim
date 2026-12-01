"""``report.md``: the top of the report as Markdown, for logs and messages."""

from __future__ import annotations

from typing import Any

from .figures import fmt
from .model import Model


def _v(x: Any) -> str:
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_v(i) for i in x) + "]"
    if isinstance(x, dict):
        return ", ".join(f"{k}={_v(v)}" for k, v in sorted(x.items()))
    if isinstance(x, str):
        return x
    return fmt(x)


def replicates_text(r: Any) -> str:
    """``6``, or ``2 populations x 10 traits draws`` for a scenario with draws."""
    if isinstance(r, dict):
        if set(r) == {"population"}:
            return str(r["population"])
        return " x ".join(f"{v} {'populations' if k == 'population' else k + ' draws'}"
                          for k, v in r.items())
    return "-" if r is None else str(r)


def render_markdown(model: Model, title: str = "Verification report") -> str:
    p, cov, cnt, att, conv = (model.provenance(), model.coverage(), model.counts(),
                              model.attention(), model.conventions())
    out = [f"# {title}", "", "## What was checked", ""]
    out += [f"- document: `{_v(p['tex'])}`", f"- document digest: `{_v(p['tex_digest'])}`",
            f"- commit: `{_v(p['commit'])}`", f"- plan digest: `{p['plan_digest']}`",
            f"- tools: {', '.join(p['tools']) or '-'}", f"- profile: {', '.join(p['profiles']) or '-'}",
            "- replicates: " + ("; ".join(f"{k} {', '.join(str(x) for x in v)}" for k, v in p["replicates"].items()) or "-"),
            "- seeds: " + ("; ".join(f"{s['scenario']}/{s['profile']} {s['seed']}" for s in p["seeds"]) or "-")]
    out += ["", "## Scenarios", "", "| scenario | profile | individuals | sites | generations | replicates |",
            "|---|---|---|---|---|---|"]
    for x in model.scenario_sizes():
        if x["profile"] is None:
            out.append(f"| {model.scenario_text(x['scenario'])} | {x['kind']} | - | - | - | - |")
            continue
        out.append(f"| {model.scenario_text(x['scenario'])} | {x['profile']} | {_v(x['individuals'])} | {_v(x['sites'])} | "
                   f"{_v(x['generations'])} | {replicates_text(x['replicates'])} |")
    out += ["", "## Coverage", ""]
    out += [f"- {k.replace('_', ' ')}: {_v(v)}" for k, v in cov["counts"].items()]
    out += [f"- {x['kind']} `{x['label']}` {x['status']}: {x['reason'] or ''}".rstrip() for x in cov["not_active"]]
    out += ["", "## Results", "", f"{cnt['total']} results.", ""]
    verdicts = list(cnt["by_verdict"])
    out.append("| method | " + " | ".join(verdicts) + " | total |")
    out.append("|---|" + "---|" * (len(verdicts) + 1))
    for m, d in cnt["by_method"].items():
        out.append(f"| {m} | " + " | ".join(str(d.get(v, "")) for v in verdicts) + f" | {sum(d.values())} |")
    out.append("| all | " + " | ".join(str(cnt["by_verdict"][v]) for v in verdicts) + f" | {cnt['total']} |")
    titles = {"discrepancy": "Discrepancies", "unexpected_violation": "Unexpected violations",
              "structural_measured_conflict": "Structural verdict and measurement disagree",
              "vacuous": "Checks that cannot fail (vacuous)",
              "inconclusive": "Inconclusive", "error": "Errors"}
    for key, title_ in titles.items():
        lst = att[key]
        if key == "error" and not lst:
            continue
        out += ["", f"## {title_} ({len(lst)})", ""]
        if not lst:
            out.append("none")
        for x in lst:
            rel = f", {x['relation']}" if x.get("relation") else ""
            line = f"- `{x['id']}` [{x['check']}, {x['method']}{rel}, {model.scenario_text(x['scenario'])}]: {x['verdict']}"
            if key == "inconclusive":
                line += (f", needs {_v(x['replicates_needed'])} replicates" if x["replicates_needed"] is not None
                         else ", replicates needed not stated")
                if x["replicates"] is not None:
                    line += f" (have {_v(x['replicates'])})"
            elif x["message"]:
                line += f" ({x['message']})"
            out.append(line)
    out += ["", "## Conventions in use", ""]
    out += [f"- {k}: {_v(v)}" for k, v in conv["conventions"].items()]
    if conv["tolerance"]:
        out.append("- tolerances: " + _v(conv["tolerance"]))
    notes = conv["notes"]
    if isinstance(notes, dict):
        out += [f"- note `{k}`: {_v(v)}" for k, v in sorted(notes.items())]
    elif isinstance(notes, list):
        out += [f"- note: {_v(n)}" for n in notes]
    if model.skipped and any(model.skipped.values()):
        out += ["", "## Lines not used", ""]
        out += [f"- {k.replace('_', ' ')}: {v}" for k, v in sorted(model.skipped.items()) if v]
    return "\n".join(out) + "\n"
