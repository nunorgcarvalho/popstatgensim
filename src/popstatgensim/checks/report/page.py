"""The report as one self-contained HTML file: a static template, no scripts of its own beyond
KaTeX (pinned, from a CDN) to typeset the document's LaTeX. The text on the page is the plan's
(quotes, statements, notes) and the records' (reasons, messages); the rest is labels.

Output is a pure function of the plan and the records: sorted everywhere, no clock."""

from __future__ import annotations

import json
import re
from html import escape
from typing import Any

from .figures import MAX_POINTS, figure_svg, fitted_slope, fmt
from .model import CHECKS, METHODS, Model, diagnosis_of, is_flag, rank

KATEX = "0.16.9"
KATEX_BASE = f"https://cdnjs.cloudflare.com/ajax/libs/KaTeX/{KATEX}"
KATEX_SRI = {
    "katex.min.css": "sha384-n8MVd4RsNIU0tAv4ct0nTaAbDJwPJzDEaqSD1odI+WdtXRGWt2kTvGFasHpSy3SV",
    "katex.min.js": "sha384-XjKyOOlGwcjNTAIQHIpgOno0Hl1YQqzUOEleOLALmuqehneUG+vnGctmUb0ZY0l8",
    "contrib/auto-render.min.js": "sha384-+VBxd3r6XgURycqtZ117nYw44OOcIax56Z4dCRWbxyPt0Koah1uHoK0o4+/RRE05",
}

TABLE_COLUMNS = ("target", "label", "generation", "value", "driver", "lhs", "rhs", "deviation", "se",
                 "se_within", "z_score", "band", "verdict", "replicates_needed")
SKIP_COLUMNS = {"interval", "flags", "messages", "confidence_z", "quantile", "df"}


def e(x: Any) -> str:
    return escape("" if x is None else str(x), quote=True)


# -- text with TeX in it ------------------------------------------------------------------------

_ENV = re.compile(r"^\s*\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}(.*)\\end\{\1\}\s*$", re.S)


def tex_inline(s: Any) -> str:
    """Document text as HTML: escaped, with the TeX in it left for KaTeX and the few text
    commands a box statement uses turned into markup. ``\\assumptionid{X}`` shows X as code."""
    t = e(s)
    t = re.sub(r"\\assumptionid\{([^{}]*)\}", r"<code>\1</code>", t)
    t = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"<em>\1</em>", t)
    t = re.sub(r"\\textbf\{([^{}]*)\}", r"<strong>\1</strong>", t)
    return t.replace("~", "&nbsp;")


def tex_display(quote: Any) -> str:
    """A claim's quoted TeX as display math when it is an equation-like environment, else as text."""
    q = str(quote or "")
    m = _ENV.match(q)
    if not m:
        return f'<div class="eq">{tex_inline(q)}</div>'
    env, body = m.group(1), m.group(2)
    body = re.sub(r"\\label\{[^{}]*\}|\\nonumber|\\notag", "", body).strip()
    base = env.rstrip("*")
    if base != "equation":
        inner = {"align": "aligned", "gather": "gathered", "multline": "gathered", "eqnarray": "aligned"}[base]
        body = f"\\begin{{{inner}}}{body}\\end{{{inner}}}"
    return f'<div class="eq">\\[{e(body)}\\]</div>'


# -- values -------------------------------------------------------------------------------------

def fv(x: Any) -> str:
    if isinstance(x, (list, tuple)):
        items = [fv(v) for v in x[:6]]
        return "[" + ", ".join(items) + (", ..." if len(x) > 6 else "") + "]"
    if isinstance(x, dict):
        return ", ".join(f"{e(k)}={fv(v)}" for k, v in sorted(x.items()))
    return fmt(x) if not isinstance(x, str) else e(x)


def tolerance_text(t: Any) -> str:
    if not isinstance(t, dict):
        return fv(t)
    parts = [f"{k} {fv(t[k])}" for k in ("rel", "abs") if k in t]
    if "of" in t:
        parts.append(f"of {e(t['of'])}")
    parts += [f"{e(k)} {fv(v)}" for k, v in sorted(t.items()) if k not in ("rel", "abs", "of")]
    return ", ".join(parts)


def relation_text(relation: Any, minimum: Any = None) -> str | None:
    """The relation a result judged, as people read it: ``left = right``, ``left > right + min``
    (design 4.6: a sign or inequality claim is judged against ``min``, not a band)."""
    if not relation:
        return None
    r = str(relation)
    if r in (">", "<", "!=") and minimum:
        m = fv(minimum)
        return {">": f"left - right > {m}", "<": f"left - right < -{m}",
                "!=": f"|left - right| > {m}"}[r]
    return f"left {r} right"


def badge(verdict: Any) -> str:
    v = str(verdict)
    cls = v if v.isidentifier() else "none"
    return f'<span class="badge v-{e(cls)}">{e(v.replace("_", " "))}</span>'


def tag(text: Any, cls: str = "") -> str:
    return f'<span class="tag {cls}">{e(str(text).replace("_", " "))}</span>'


# -- one result record --------------------------------------------------------------------------

def table_html(rows: list, big: int = 12) -> str:
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return ""
    keys = [k for k in TABLE_COLUMNS
            if any(r.get(k) is not None for r in rows) or (k != "se_within" and any(k in r for r in rows))]
    extra = sorted({k for r in rows for k, v in r.items()
                    if k not in keys and k not in SKIP_COLUMNS and not isinstance(v, (list,))})
    keys += extra
    head = "".join(f"<th>{e(k.replace('_', ' '))}</th>" for k in keys)
    body = []
    for r in rows:
        cells = []
        for k in keys:
            v = r.get(k)
            cells.append(f'<td>{badge(v) if k == "verdict" and v is not None else fv(v)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    tbl = f'<div class="scroll"><table class="rows"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    if len(rows) > big:
        return f"<details><summary>{len(rows)} rows</summary>{tbl}</details>"
    return tbl


def sweep_html(sw: Any, title: str | None = None) -> str:
    if not isinstance(sw, dict):
        return ""
    out = []
    param = sw.get("parameter")
    head = []
    if title:
        head.append(f"sweep: <strong>{e(title)}</strong>")
    if isinstance(param, dict):
        head.append("swept: " + ", ".join(f"<code>{e(k)}</code> over {fv(v)}" for k, v in sorted(param.items())))
    if sw.get("driver"):
        head.append(f"driver: <code>{e(sw['driver'])}</code>")
    if sw.get("own") is not None:
        head.append(f"this scenario: {fv(sw['own'])}")
    if head:
        out.append('<p class="meta">' + "; ".join(head) + "</p>")
    for t in sw.get("targets") or []:
        if not isinstance(t, dict):
            continue
        items = []
        if t.get("own_verdict") is not None:
            items.append(("at this scenario's value", badge(t["own_verdict"])))
        if t.get("trips_between"):
            items.append(("trips between", fv(t["trips_between"])))
        if t.get("trips_at") is not None:
            items.append(("tripping point", fv(t["trips_at"])))
        if t.get("trips_at_driver") is not None:
            items.append(("at driver", fv(t["trips_at_driver"])))
        if t.get("margin") is not None:
            items.append(("margin", fv(t["margin"])))
        if t.get("tripped") is not None:
            items.append(("tripped", fv(t["tripped"])))
        dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items)
        out.append(f'<div class="target"><div class="tname"><code>{e(t.get("id"))}</code></div><dl class="kv">{dl}</dl></div>')
    return "".join(out)


def panel(rec: dict, show_method: bool = True, model: Model | None = None) -> str:
    """One result record as a block: verdict, numbers, reasons, figure, rows, messages."""
    head = [badge(rec.get("verdict")), tag(rec.get("check"), "check")]
    if show_method:
        head.append(tag(rec.get("method"), "method"))
    if rec.get("profile"):
        head.append(tag(f"profile {rec['profile']}"))
    for f in rec.get("flags") or []:
        head.append(tag(f, "flag-bad" if f in ("unexpected_violation", "structural_measured_conflict") else "flag"))
    d = diagnosis_of(rec)
    if d:
        head.append(tag(d, "diag-" + d if d.isidentifier() else ""))
    prov = rec.get("provenance") or {}
    parts = ['<div class="panel">', f'<div class="phead">{"".join(head)}</div>']
    if prov.get("check"):
        parts.append(f'<div class="meta"><code>{e(prov["check"])}</code></div>')
    if rec.get("reason"):
        parts.append(f'<p class="reason">{e(rec["reason"])}</p>')
    because = [b for b in (rec.get("because") or [])]
    if because:
        li = []
        for b in because:
            if isinstance(b, dict):
                li.append(f"<li><code>{e(b.get('path'))}</code> {e(b.get('reason'))}</li>")
            else:
                li.append(f"<li>{e(b)}</li>")
        parts.append(f'<ul class="because">{"".join(li)}</ul>')
    rel = rec.get("relation")
    nums = [("relation", relation_text(rel, rec.get("min"))),
            ("left", rec.get("lhs")), ("right", rec.get("rhs")), ("deviation", rec.get("deviation")),
            ("SE", rec.get("se")), ("SE within run", rec.get("se_within")), ("z", rec.get("z")), ("band", rec.get("band")),
            ("replicates", rec.get("replicates")), ("error scale", rec.get("error_scale")),
            ("reverse slope", rec.get("reverse_slope")), ("slope product", rec.get("slope_product"))]
    cells = [f"<dt>{k}</dt><dd>{e(v) if isinstance(v, str) else fv(v)}</dd>" for k, v in nums if v is not None]
    if rec.get("tolerance"):
        cells.append(f"<dt>tolerance</dt><dd>{tolerance_text(rec['tolerance'])}</dd>")
    if rec.get("confidence_z") is not None:
        cells.append(f"<dt>interval z</dt><dd>{fv(rec['confidence_z'])}</dd>")
    if rec.get("quantile") is not None:
        cells.append(f"<dt>interval quantile</dt><dd>{fv(rec['quantile'])}"
                     + (f" (Student, {fv(rec['df'])} df)" if rec.get("df") is not None else " (normal)")
                     + "</dd>")
    if rec.get("replicates_needed") is not None:
        cells.append(f'<dt>replicates needed</dt><dd class="need">{fv(rec["replicates_needed"])}</dd>')
    if cells:
        parts.append(f'<dl class="kv">{"".join(cells)}</dl>')
    svg = figure_svg(rec.get("figure"), fitted_slope(rec), MAX_POINTS)
    if svg:
        parts.append(f'<div class="figwrap">{svg}</div>')
    parts.append(sweep_html(rec.get("sweep"), model.sweep_title(rec) if model is not None else None))
    parts.append(table_html(rec.get("table") or []))
    msgs = [m for m in (rec.get("messages") or []) if isinstance(m, str)]
    if msgs:
        parts.append('<ul class="msgs">' + "".join(f"<li>{e(m)}</li>" for m in msgs) + "</ul>")
    parts.append("</div>")
    return "".join(parts)


# -- cards ------------------------------------------------------------------------------------

def chips(model: Model, rec: dict) -> str:
    """The assumptions in force at a claim, in this scenario, colored by their status there; the
    ones the claim rests on are marked."""
    rests = rec.get("rests_on") if isinstance(rec.get("rests_on"), dict) else {}
    # an entry is an id (older records, pathMgr) or {id, status, except_pairs, applies} (design 4.5)
    entries = {}
    for x in rec.get("in_force") or []:
        if isinstance(x, dict):
            entries[str(x.get("id"))] = x
        else:
            entries[str(x)] = {"id": str(x)}
    ids = list(entries)
    ids += [k for k in sorted(rests) if k not in ids]
    out = []
    for a in ids:
        a = str(a)
        status = rests.get(a) or model.status(a, rec.get("scenario"))
        anchor = model.item_ids.get(("assumption", a))
        ent = entries.get(a) or {}
        label = e(a)
        if ent.get("except_pairs"):
            label += f' <em>except {e(", ".join(map(str, ent["except_pairs"])))}</em>'
        if ent.get("applies") is False:
            status = "not in force here"
            label = f"<s>{label}</s>"
        inner = f'<a href="#{anchor}">{label}</a>' if anchor else label
        rest = " rests" if a in rests else ""
        out.append(f'<span class="chip c-{e(status) if str(status).isidentifier() else "none"}{rest}" '
                   f'title="{e(status)}">{inner}<small>{e(str(status).replace("_", " "))}</small></span>')
    return "".join(out)


def scenario_name(model: Model, sc: Any) -> str:
    """A scenario by its title, with its id beside it in code; the id alone when it has no title."""
    t = model.scenario_title(sc)
    return (f'<strong class="stitle">{e(t)}</strong> ' if t else "") + f"<code>{e(sc)}</code>"


def scenario_title(model: Model, sc: str | None) -> str:
    if sc is None:
        return '<h4 class="scen">(no scenario)</h4>'
    desc = ((model.plan.get("scenarios") or {}).get(sc) or {}).get("description")
    return (f'<h4 class="scen">{scenario_name(model, sc)}'
            + (f' <span class="desc">{e(desc)}</span>' if desc else "") + "</h4>")


def scope_html(model: Model, it: dict) -> str:
    ends = it.get("ends") or {}
    sec = e(it.get("section"))
    text = f"in force from {sec}"
    kind = ends.get("kind")
    anchor = ends.get("anchor") or {}
    where = anchor.get("value")
    if kind == "revoked_at":
        text += f"; revoked at <q>{tex_inline(where)}</q>"
    elif kind == "until":
        text += f"; until <q>{tex_inline(where)}</q>"
    elif kind == "replaced_by":
        text += f"; replaced by <code>{e(ends.get('id'))}</code>"
    elif kind == "never":
        text += "; not revoked"
    for pe in it.get("partial_ends") or []:
        if isinstance(pe, dict):
            text += f"; for pairs {fv(pe.get('pairs'))} {e(pe.get('kind'))} <q>{tex_inline((pe.get('anchor') or {}).get('value'))}</q>"
    for ce in it.get("conditional_ends") or []:
        if isinstance(ce, dict):
            text += f"; if {fv(ce.get('when'))}: {e((ce.get('ends') or ce).get('kind'))}"
    return f'<p class="meta">{text}</p>'


def justifies_of(model: Model, it: dict) -> list[str]:
    out = list(it.get("justifies") or [])
    block = (it.get("checks") or {}).get("sensitivity")
    if isinstance(block, dict):
        for t in block.get("targets") or []:
            tid = str(t).split(".")[0]
            if tid not in out:
                out.append(tid)
    return out


def link(model: Model, label: str) -> str:
    a = model.item_ids.get(("assumption", label)) or model.item_ids.get(("claim", label))
    return f'<a href="#{a}"><code>{e(label)}</code></a>' if a else f"<code>{e(label)}</code>"


def item_card(model: Model, it: dict) -> str:
    kind, label = it.get("kind"), str(it.get("label"))
    recs = model.sort_records(model.records_of(str(kind), label))
    anchor = model.item_ids[(kind, label)]
    sub = it.get("assumption_kind") or kind
    status = it.get("status")
    out = [f'<article class="card {e(kind)}" id="{anchor}">']
    out.append(f'<header><span class="kind">{e(str(sub).replace("_", " "))}</span> <h3><code>{e(label)}</code></h3>')
    if status not in (None, "active"):
        out.append(tag(f"{status}", "flag"))
    if it.get("excluded"):
        out.append(tag("excluded", "flag"))
    out.append("</header>")
    if kind == "claim":
        out.append(tex_display(it.get("quote")))
        out.append(f'<p class="meta">{e(it.get("claim_kind") or "")} claim; methods {fv(it.get("methods"))}; '
                   f'scenarios {fv(it.get("scenarios"))}; rests on '
                   + (", ".join(link(model, str(a)) for a in it.get("rests_on") or []) or "nothing") + "</p>")
    else:
        out.append(f'<blockquote>{tex_inline(it.get("statement") or it.get("quote"))}</blockquote>')
        out.append(scope_html(model, it))
        jus = justifies_of(model, it)
        if jus:
            out.append('<p class="meta">justifies ' + ", ".join(link(model, j) for j in jus) + "</p>")
        exp = it.get("expect")
        if isinstance(exp, dict) and exp:
            out.append('<p class="meta">expected: ' + ", ".join(
                f"<code>{e(k)}</code> {e(v)}" for k, v in sorted(exp.items())) + "</p>")
    if it.get("note"):
        out.append(f'<p class="note">{tex_inline(it["note"])}</p>')
    if it.get("reason"):
        out.append(f'<p class="reason">{e(it["reason"])}</p>')
    if not recs:
        out.append('<p class="meta none">no results for this item</p>')
    for sc in model.scenarios_of(recs):
        group = [r for r in recs if r.get("scenario") == sc]
        out.append(f'<section class="scenario">{scenario_title(model, sc)}')
        if kind == "claim":
            methods = sorted({str(r.get("method")) for r in group}, key=lambda m: rank(m, METHODS))
            out.append(f'<div class="methods n{min(len(methods), 4)}">')
            for m in methods:
                out.append(f'<div class="mcol"><div class="mhead">{e(m)}</div>'
                           + "".join(panel(r, show_method=False, model=model) for r in group if str(r.get("method")) == m)
                           + "</div>")
            out.append("</div>")
            first = next((r for r in group if r.get("in_force") or r.get("rests_on")), None)
            if first is not None:
                out.append(f'<div class="chips">{chips(model, first)}</div>')
        else:
            out.append('<div class="panels">' + "".join(panel(r, model=model) for r in group) + "</div>")
        out.append("</section>")
    out.append("</article>")
    return "".join(out)


def outside_card(model: Model, key: tuple[str, str]) -> str:
    recs = model.sort_records(model.records_of(*key))
    anchor = model.item_ids[key]
    out = [f'<article class="card outside" id="{anchor}"><header><span class="kind">{e(key[0])}</span> '
           f"<h3><code>{e(key[1])}</code></h3></header>"]
    for sc in model.scenarios_of(recs):
        out.append(f'<section class="scenario">{scenario_title(model, sc)}<div class="panels">'
                   + "".join(panel(r, model=model) for r in recs if r.get("scenario") == sc) + "</div></section>")
    out.append("</article>")
    return "".join(out)


# -- the top ----------------------------------------------------------------------------------

def count_table(model: Model) -> str:
    c = model.counts()
    verdicts = list(c["by_verdict"])
    head = "".join(f"<th>{badge(v)}</th>" for v in verdicts)
    rows = []
    for m, d in c["by_method"].items():
        rows.append(f"<tr><th>{e(m)}</th>" + "".join(f"<td>{d.get(v, '')}</td>" for v in verdicts)
                    + f"<td>{sum(d.values())}</td></tr>")
    total = "<tr class=\"tot\"><th>all</th>" + "".join(f"<td>{c['by_verdict'][v]}</td>" for v in verdicts) \
            + f"<td>{c['total']}</td></tr>"
    return (f'<div class="scroll"><table class="counts"><thead><tr><th>method</th>{head}<th>total</th></tr></thead>'
            f'<tbody>{"".join(rows)}{total}</tbody></table></div>')


ATTENTION_TITLES = {
    "discrepancy": "Discrepancies",
    "unexpected_violation": "Unexpected violations",
    "structural_measured_conflict": "Structural verdict and measurement disagree",
    "vacuous": "Checks that cannot fail (vacuous)",
    "inconclusive": "Inconclusive",
    "error": "Errors",
}


def attention_html(model: Model) -> str:
    att = model.attention()
    out = []
    for key, title in ATTENTION_TITLES.items():
        lst = att[key]
        if not lst and key == "error":
            continue
        out.append(f'<div class="att"><h4>{title} <span class="n">{len(lst)}</span></h4>')
        if not lst:
            out.append('<p class="meta none">none</p></div>')
            continue
        li = []
        for x in lst:
            need = ""
            if key == "inconclusive":
                need = (f' <span class="need">needs {fv(x["replicates_needed"])} replicates'
                        f'{"" if x["replicates"] is None else f" (have {fv(x["replicates"])})"}</span>'
                        if x["replicates_needed"] is not None else ' <span class="meta">replicates needed not stated</span>')
            msg = f' <span class="meta">{e(x["message"])}</span>' if x["message"] and key != "inconclusive" else ""
            name = f'<a href="#{x["anchor"]}"><code>{e(x["id"])}</code></a>' if x["anchor"] else f'<code>{e(x["id"])}</code>'
            rel = f' {tag(x["relation"], "rel")}' if x.get("relation") else ""
            li.append(f'<li>{name} {tag(x["check"], "check")} {tag(x["method"], "method")}{rel} '
                      f'{scenario_name(model, x["scenario"]) if x["scenario"] else "<code>-</code>"} '
                      f'{badge(x["verdict"])}{need}{msg}</li>')
        out.append("<ul>" + "".join(li) + "</ul></div>")
    return "".join(out)


def provenance_html(model: Model) -> str:
    p = model.provenance()
    rows = [("document", f"<code>{e(p['tex'])}</code>"), ("document digest", f"<code>{e(p['tex_digest'])}</code>"),
            ("commit", f"<code>{e(p['commit'])}</code>"), ("plan digest", f"<code>{e(p['plan_digest'])}</code>"),
            ("tools", ", ".join(e(t) for t in p["tools"]) or "-"),
            ("profile", ", ".join(e(t) for t in p["profiles"]) or "-"),
            ("replicates", ", ".join(f"<code>{e(k)}</code> {', '.join(str(x) for x in v)}" for k, v in p["replicates"].items()) or "-"),
            ("seeds", ", ".join(f"<code>{e(s['scenario'])}</code>/{e(s['profile'])} {e(s['seed'])}" for s in p["seeds"]) or "-"),
            ("record schemas", ", ".join(e(s) for s in p["record_schemas"]) or "-")]
    return '<dl class="kv wide">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>"


def scenarios_html(model: Model) -> str:
    """Each scenario's sizes, so that a reader knows how small a toy run was."""
    from .markdown import replicates_text

    rows = []
    for x in model.scenario_sizes():
        if x["profile"] is None:
            rows.append(f"<tr><th>{scenario_name(model, x['scenario'])}</th><td colspan=\"5\">{e(x['kind'])}</td></tr>")
            continue
        rows.append(f"<tr><th>{scenario_name(model, x['scenario'])}</th><td>{e(x['profile'])}</td>"
                    f"<td>{fv(x['individuals'])}</td><td>{fv(x['sites'])}</td>"
                    f"<td>{fv(x['generations'])}</td><td>{e(replicates_text(x['replicates']))}</td></tr>")
    return ('<div class="scroll"><table class="counts"><thead><tr><th>scenario</th><th>profile</th>'
            '<th>individuals</th><th>sites</th><th>generations</th><th>replicates</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def coverage_html(model: Model) -> str:
    cov = model.coverage()
    cells = "".join(f"<dt>{e(k.replace('_', ' '))}</dt><dd>{fv(v)}</dd>" for k, v in cov["counts"].items())
    out = [f'<dl class="kv wide">{cells}</dl>']
    if cov["sync"]:
        out.append('<p class="meta">sync: ' + ", ".join(f"{e(k)} {fv(v)}" for k, v in sorted(cov["sync"].items())) + "</p>")
    if cov["not_active"]:
        out.append("<ul>" + "".join(
            f"<li><code>{e(x['label'])}</code> {tag(x['status'], 'flag')} {e(x['reason'] or '')}</li>"
            for x in cov["not_active"]) + "</ul>")
    return "".join(out)


def conventions_html(model: Model) -> str:
    c = model.conventions()
    out = ['<dl class="kv wide">' + "".join(f"<dt>{e(k)}</dt><dd>{fv(v)}</dd>" for k, v in c["conventions"].items()) + "</dl>"]
    tol = c["tolerance"]
    if tol:
        out.append('<p class="meta">tolerances: ' + ", ".join(
            f"{e(k)} {tolerance_text(v) if isinstance(v, dict) else fv(v)}" for k, v in sorted(tol.items())) + "</p>")
    notes = c["notes"]
    if isinstance(notes, dict) and notes:
        out.append("<ul>" + "".join(f"<li><code>{e(k)}</code> {tex_inline(v if isinstance(v, str) else json.dumps(v, sort_keys=True))}</li>"
                                    for k, v in sorted(notes.items())) + "</ul>")
    elif isinstance(notes, list) and notes:
        out.append("<ul>" + "".join(f"<li>{tex_inline(n)}</li>" for n in notes) + "</ul>")
    return "".join(out)


# -- the page ---------------------------------------------------------------------------------

CSS = """
:root{--bg:#fafaf7;--fg:#1f2328;--mut:#5b6470;--card:#fff;--line:#d9dce1;--accent:#1f5fbf;
--good:#1a7f37;--goodbg:#dcf3e2;--bad:#b3261e;--badbg:#fbe1de;--warn:#8a5a00;--warnbg:#fdf0cc;
--none:#58606b;--nonebg:#e9ebee;--band:#1f5fbf22;--ax:#8a929c;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#14171b;--fg:#e3e6ea;--mut:#9aa4b0;
--card:#1c2026;--line:#2f353d;--accent:#7fb0ff;--good:#6fd08c;--goodbg:#173a24;--bad:#ff8f86;--badbg:#472220;
--warn:#f0c15a;--warnbg:#41330f;--none:#a8b0ba;--nonebg:#2a2f36;--band:#7fb0ff2e;--ax:#6b7480;}}
:root[data-theme="dark"]{--bg:#14171b;--fg:#e3e6ea;--mut:#9aa4b0;--card:#1c2026;--line:#2f353d;--accent:#7fb0ff;
--good:#6fd08c;--goodbg:#173a24;--bad:#ff8f86;--badbg:#472220;--warn:#f0c15a;--warnbg:#41330f;--none:#a8b0ba;
--nonebg:#2a2f36;--band:#7fb0ff2e;--ax:#6b7480;}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:.4em 0}h2{font-size:1.2rem;margin:1.6em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:.2em}
h3{font-size:1.05rem;margin:0;display:inline}h4{font-size:.95rem;margin:.9em 0 .3em}
a{color:var(--accent)}code{font:.88em ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}
.top{display:grid;gap:12px}
.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.box h3{display:block;margin-bottom:.4em}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:.3em 0}
.kv dt{color:var(--mut)}.kv dd{margin:0;overflow-wrap:anywhere}
.kv.wide dt{font-size:.9rem}
.meta{color:var(--mut);font-size:.9rem;margin:.3em 0}.none{font-style:italic}
.n{background:var(--nonebg);border-radius:9px;padding:0 7px;font-size:.8rem;font-weight:400}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:12px 0;
border-left:4px solid var(--accent)}
.card.claim{border-left-color:var(--good)}.card.outside{border-left-color:var(--none)}
.card header{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline}
.kind{font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;color:var(--mut)}
blockquote{margin:.5em 0;padding-left:10px;border-left:2px solid var(--line)}
.eq{overflow-x:auto;padding:4px 0}
.scenario{margin-top:.6em;border-top:1px dashed var(--line)}
.scen{display:flex;flex-wrap:wrap;gap:6px;align-items:baseline}.desc{color:var(--mut);font-weight:400}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:10px}
.methods{display:grid;gap:10px;grid-template-columns:1fr}
@media (min-width:760px){.methods.n2{grid-template-columns:1fr 1fr}.methods.n3,.methods.n4{grid-template-columns:repeat(3,1fr)}}
.mhead{font-size:.8rem;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin-bottom:4px}
.mcol{min-width:0}
.panel{border:1px solid var(--line);border-radius:6px;padding:8px 10px;margin-bottom:8px;min-width:0}
.phead{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.badge{border-radius:4px;padding:1px 8px;font-size:.82rem;font-weight:600;background:var(--nonebg);color:var(--none);white-space:nowrap}
.badge.v-holds,.badge.v-by_construction{background:var(--goodbg);color:var(--good)}
.badge.v-violated,.badge.v-error{background:var(--badbg);color:var(--bad)}
.badge.v-inconclusive{background:var(--warnbg);color:var(--warn)}
.tag{border:1px solid var(--line);border-radius:4px;padding:0 6px;font-size:.78rem;color:var(--mut);white-space:nowrap}
.tag.flag-bad,.tag.diag-discrepancy{border-color:var(--bad);color:var(--bad)}
.tag.flag{border-color:var(--warn);color:var(--warn)}
.need{color:var(--warn);font-weight:600}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.chip{border:1px solid var(--line);border-radius:12px;padding:1px 9px;font-size:.85rem;background:var(--nonebg);color:var(--none)}
.chip small{margin-left:6px;opacity:.85}.chip.rests{border-width:2px;font-weight:600}
.chip.c-holds,.chip.c-by_construction{background:var(--goodbg);color:var(--good)}
.chip.c-violated,.chip.c-error{background:var(--badbg);color:var(--bad)}
.chip.c-inconclusive{background:var(--warnbg);color:var(--warn)}
.chip a{color:inherit}
.scroll{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;font-size:.85rem}
th,td{border-bottom:1px solid var(--line);padding:2px 8px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead th{color:var(--mut);font-weight:600}
.counts tr.tot th,.counts tr.tot td{font-weight:700}
.figwrap{margin:6px 0}.fig{width:100%;max-width:460px;height:auto;display:block}
.fig .ax{stroke:var(--ax);stroke-width:1}.fig .tk{fill:var(--mut);font-size:9px}
.fig .band{fill:var(--band)}.fig .bandline{fill:none;stroke:var(--accent);stroke-width:1;stroke-dasharray:3 2}
.fig .curve{fill:none;stroke:var(--ax);stroke-width:1}
.fig .ident{stroke:var(--ax);stroke-width:1;stroke-dasharray:2 3}.fig .fit{stroke:var(--accent);stroke-width:1.2}
.fig .trip{stroke:var(--bad);stroke-width:1;stroke-dasharray:4 3}
.fig .pt{fill:var(--none)}.fig .bar{stroke:var(--none);stroke-width:1.4}
.fig .v-holds,.fig .v-by_construction{fill:var(--good);stroke:var(--good)}
.fig .v-violated,.fig .v-error{fill:var(--bad);stroke:var(--bad)}
.fig .v-inconclusive{fill:var(--warn);stroke:var(--warn)}
.fig line.bar{fill:none}
ul{padding-left:1.2em;margin:.3em 0}li{margin:.15em 0}
.because,.msgs{font-size:.88rem;color:var(--mut)}
.reason{margin:.3em 0}.note{margin:.4em 0;color:var(--mut)}
details summary{cursor:pointer;color:var(--mut);font-size:.85rem}
.target{margin:.3em 0}.tname{font-size:.9rem}
.sec{margin-top:1.8em}
nav.toc{font-size:.9rem}nav.toc a{margin-right:10px}
@media (max-width:520px){main{padding:16px}.kv{grid-template-columns:1fr}.kv dt{margin-top:4px}}
@media print{body{background:#fff;color:#000}.card{break-inside:avoid}}
"""


def head_html(macros: dict[str, str], title: str) -> str:
    sri = KATEX_SRI
    macros_json = json.dumps(macros, sort_keys=True, ensure_ascii=True).replace("<", "\\u003c")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        f"<title>{e(title)}</title>\n"
        f'<link rel="stylesheet" href="{KATEX_BASE}/katex.min.css" integrity="{sri["katex.min.css"]}" crossorigin="anonymous">\n'
        f"<style>{CSS}</style>\n"
        f'<script defer src="{KATEX_BASE}/katex.min.js" integrity="{sri["katex.min.js"]}" crossorigin="anonymous"></script>\n'
        f'<script defer src="{KATEX_BASE}/contrib/auto-render.min.js" integrity="{sri["contrib/auto-render.min.js"]}" '
        'crossorigin="anonymous"></script>\n'
        f'<script type="application/json" id="tex-macros">{macros_json}</script>\n'
        "<script>\n"
        "document.addEventListener('DOMContentLoaded',function(){\n"
        " if(typeof renderMathInElement!=='function')return;\n"
        " var macros={};try{macros=JSON.parse(document.getElementById('tex-macros').textContent)}catch(x){}\n"
        " renderMathInElement(document.getElementById('report'),{macros:macros,throwOnError:false,trust:false,"
        "delimiters:[{left:'$$',right:'$$',display:true},{left:'\\\\[',right:'\\\\]',display:true},"
        "{left:'\\\\(',right:'\\\\)',display:false},{left:'$',right:'$',display:false}]});\n"
        "});\n</script>\n</head>\n"
    )


def render_page(model: Model, macros: dict[str, str] | None = None, title: str = "Verification report") -> str:
    parts = [head_html(macros or {}, title), '<body><main id="report">', f"<h1>{e(title)}</h1>"]
    parts.append('<section class="top" id="top">')
    parts.append(f'<div class="box"><h3>What was checked</h3>{provenance_html(model)}</div>')
    parts.append(f'<div class="box"><h3>Scenarios</h3>{scenarios_html(model)}</div>')
    parts.append(f'<div class="box"><h3>Coverage</h3>{coverage_html(model)}</div>')
    parts.append(f'<div class="box"><h3>Results by method and verdict</h3>{count_table(model)}</div>')
    parts.append(f'<div class="box"><h3>Needs attention</h3>{attention_html(model)}</div>')
    parts.append(f'<div class="box"><h3>Conventions in use</h3>{conventions_html(model)}</div>')
    parts.append("</section>")
    parts.append('<h2 class="sec">The document</h2>')
    for sec, items in model.section_order():
        parts.append(f'<h2>{tex_inline(sec) if sec else "(before the first section)"}</h2>')
        parts.extend(item_card(model, it) for it in items)
    if model.outside:
        parts.append('<h2>Results not in the plan</h2>')
        parts.extend(outside_card(model, k) for k in model.outside)
    parts.append("</main></body></html>\n")
    return "\n".join(parts)
