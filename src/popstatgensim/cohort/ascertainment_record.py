"""The ascertainment record: what a simulation run records about how its sample was drawn.

`AscertainmentRecord` is made from the `AscertainmentResult` of a draw (`ascertain`,
`sample_cohort`) and holds, as counts and plain values only:

* the design (as a dict), its SHA-256 digest, the seed, the stream and the uniforms mode;
* per stage, in design order: the rule, the link, the kinds of its terms, the number at risk and
  the number passed, and what the engine solved (the intercept, the mean propensity, the
  expected number passed);
* the enrichment: members by the stage that first included them;
* optionally (given the population) the composition of the people at risk and of the members by
  sex, community and birth year, and how many members have a member relative of each kind.

The record is generic over terms: a stage lists the ``kind`` of each term in the design, so a new
kind of term appears in it without any change here.

Saved with the cohort, ``save(path)`` writes an ``.npz`` (the other records' format,
`cohort.records`) holding the record as JSON text and the members of the cohort with the stage
that first included each, so ``load(path)`` reads the record and ``cohort(pop)`` rebuilds the
cohort. ``person=True`` adds the population-sized arrays (per person of the universe: the last
stage passed, the stage that included them, each drawing stage's propensity where it was
kept). Those arrays are global indices and numbers of a simulated population, and are written
only on request.

`AscertainmentRecord.card` is the ascertainment card: a short markdown summary of the design
and its realized counts. It holds counts and design values only, never an individual's index.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ascertainment import CROSS, Ascertainment, AscertainmentResult, _relation_hits

__all__ = ["AscertainmentRecord", "SCHEMA_VERSION"]

#: Version of the record's dict form.
SCHEMA_VERSION = 1

_RELATIONS = ("parents", "children", "full_siblings", "half_siblings", "mates")


def _json_safe(x):
    from ..estimators._neff import json_safe

    return json_safe(x)


def _term_kinds(stage_dict: dict) -> list:
    """The kind of each term, then each shared effect as ``shared:<grouping>`` (two crossed
    groupings: ``shared:<g1>×<g2>``)."""
    def label(by):
        return by if isinstance(by, str) else CROSS.join(by)

    return ([t.get("kind") for t in stage_dict.get("terms") or ()]
            + [f"shared:{label(e.get('by'))}" for e in stage_dict.get("shared") or ()])


@dataclass(eq=False)
class AscertainmentRecord:
    """What a draw recorded about how the sample was drawn (see the module notes).

    Attributes
    ----------
    info : dict
        JSON-ready: ``schema``, ``design`` (dict), ``digest``, ``seed``, ``stream``,
        ``uniforms``, ``universe_size``, ``n_members``, ``sample`` (the stages whose union is
        the cohort), ``stages`` (list of dicts, design order), ``enrichment`` and, given the
        population, ``composition``.
    members : (n,) int64 or None
        Global indices of the cohort, in universe order (kept with the cohort, never printed).
    included_by : (n,) int64 or None
        For each member, the position in ``sample`` of the first stage that included it.
    person : dict of str -> ndarray
        Population-sized arrays, only when asked for (``person=True``).
    """

    info: dict
    members: np.ndarray | None = None
    included_by: np.ndarray | None = None
    person: dict = field(default_factory=dict)

    # -- building -------------------------------------------------------------------------------

    @classmethod
    def from_result(cls, res: AscertainmentResult, pop=None, *, person: bool = False
                    ) -> "AscertainmentRecord":
        design = res.design
        dd = design.to_dict()
        stages = []
        for st, sd in zip(design.stages, dd["stages"]):
            name = st.name
            s = res.solved.get(name, {})
            stages.append({
                "name": name,
                "rule": res.rule[name],
                "link": None if res.rule[name] == "filter" else st.link,
                "terms": _term_kinds(sd),
                "at_risk": int(res.at_risk[name].sum()),
                "passed": int(res.passed[name].sum()),
                "intercept": s.get("intercept"),
                "mean_propensity": s.get("mean_propensity"),
                "expected_passed": s.get("expected_passed"),
                "units": (st.draw.units if st.draw is not None else None),
                "units_drawn": s.get("units"),
                "units_passed": s.get("units_passed"),
                "rounds": res.solved.get(name, {}).get("rounds") if st.rounds else None,
            })
        by = np.asarray(res.included_by)
        per_stage = {nm: int((by == j).sum()) for j, nm in enumerate(design.sample)}
        enrichment = {
            "by_stage": per_stage,
            "first_stage": design.sample[0],
            "enriched": int((by > 0).sum()),
        }
        info = {
            "schema": SCHEMA_VERSION,
            "design": dd,
            "digest": res.digest,
            "seed": None if res.seed is None else int(res.seed),
            "stream": design.stream,
            "uniforms": res.uniforms,
            "universe_size": int(res.universe.size),
            "n_members": int(res.members.size),
            "sample": list(design.sample),
            "stages": stages,
            "enrichment": enrichment,
        }
        if res.group_sources:   # group-level variables read, with their source and values
            info["group_sources"] = res.group_sources
        rec = cls(info=_json_safe(info), members=np.asarray(res.members, np.int64),
                  included_by=by.astype(np.int64))
        if pop is not None:
            rec.info["composition"] = _json_safe(_composition(res, pop))
        if person:
            rec.person = _person_arrays(res)
        return rec

    # -- views ----------------------------------------------------------------------------------

    @property
    def digest(self) -> str:
        """The design's digest."""
        return self.info["digest"]

    @property
    def design(self) -> Ascertainment:
        """The design, rebuilt from its dict."""
        return Ascertainment.from_dict(self.info["design"])

    def counts(self) -> dict:
        """Per stage: ``{"at_risk": k, "passed": m}``."""
        return {s["name"]: {"at_risk": s["at_risk"], "passed": s["passed"]}
                for s in self.info["stages"]}

    def to_dict(self) -> dict:
        """The JSON-ready record (without the members and the population-sized arrays)."""
        return json.loads(json.dumps(self.info))

    def cohort(self, pop):
        """The cohort the record was saved with, on ``pop`` (the population it was drawn from)."""
        from .cohort import Cohort

        if self.members is None:
            raise ValueError("this record holds no members")
        return Cohort(pop, self.members)

    # -- files ----------------------------------------------------------------------------------

    def save(self, path: str | os.PathLike) -> None:
        """Write the record, the members and any population-sized arrays to an ``.npz``."""
        from .records import _save

        arrays: dict[str, Any] = {"info_json": np.array(json.dumps(self.info))}
        if self.members is not None:
            arrays["members"] = self.members
            arrays["included_by"] = self.included_by
        for k, v in self.person.items():
            arrays[f"person__{k}"] = v
        _save(path, "AscertainmentRecord", arrays)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "AscertainmentRecord":
        from .records import _open

        d = _open(path, "AscertainmentRecord")
        info = json.loads(str(d["info_json"][()]))
        if info.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unknown ascertainment record schema {info.get('schema')!r}")
        person = {k[len("person__"):]: v for k, v in d.items() if k.startswith("person__")}
        return cls(info=info, members=d.get("members"), included_by=d.get("included_by"),
                   person=person)

    # -- the card -------------------------------------------------------------------------------

    def card(self) -> str:
        """The ascertainment card: a markdown summary of the design and its realized counts."""
        i = self.info
        lines = [
            f"# Ascertainment card: {i['design'].get('name', 'custom')}",
            "",
            f"- design digest: `{i['digest'][:16]}`; seed: {i['seed']}; stream: {i['stream']}",
            f"- random numbers: {i['uniforms']}",
            f"- universe: {i['universe_size']:,}; cohort: {i['n_members']:,} "
            f"(union of {', '.join(i['sample'])})",
            "",
            "## Stages",
            "",
            "| stage | rule | link | terms | at risk | passed | rate | intercept | expected |",
            "|---|---|---|---|---:|---:|---:|---|---:|",
        ]
        for s in i["stages"]:
            rate = s["passed"] / s["at_risk"] if s["at_risk"] else None
            lines.append(
                f"| {s['name']} | {s['rule']} | {s['link'] or ''} | "
                f"{', '.join(s['terms']) or ''} | {s['at_risk']:,} | {s['passed']:,} | "
                f"{_num(rate)} | {_icpt(s['intercept'])} | {_num(s['expected_passed'], 1)} |")
        e = i["enrichment"]
        lines += ["", "## Who got in", ""]
        for nm, k in e["by_stage"].items():
            lines.append(f"- {nm}: {k:,} members first included here")
        lines.append(f"- enriched (not included by {e['first_stage']}): {e['enriched']:,}")
        units = [s for s in i["stages"] if s.get("units")]
        if units:
            lines += ["", "## Whole-unit draws", ""]
            for s in units:
                lines.append(f"- {s['name']}: whole {s['units']} units; "
                             f"{_num(s.get('units_drawn'), 0)} units among those at risk, "
                             f"{_num(s.get('units_passed'), 0)} chosen, {s['passed']:,} people "
                             "in")
        for s in i["stages"]:
            if s.get("rounds"):
                lines += ["", f"## Rounds of {s['name']}", "",
                          "| round | at risk | passed | intercept | expected |",
                          "|---:|---:|---:|---|---:|"]
                for r in s["rounds"]:
                    lines.append(f"| {r['round']} | {r['at_risk']:,} | {r['passed']:,} | "
                                 f"{_icpt(r.get('intercept'))} | "
                                 f"{_num(r.get('expected_passed'), 1)} |")
        comp = i.get("composition")
        if comp:
            lines += ["", "## Composition (counts: at risk at "
                      f"{comp['first_stage']} / members)", ""]
            for var in ("sex", "community", "birth_year"):
                tab = comp.get(var)
                if tab:
                    lines.append(f"- {var}: " + "; ".join(
                        f"{k}: {v['at_risk']:,} / {v['members']:,}" for k, v in tab.items()))
            rel = comp.get("members_with_member_relative")
            if rel:
                lines += ["", "Members with at least one member relative: "
                          + "; ".join(f"{k}: {v:,}" for k, v in rel.items())]
        return "\n".join(lines) + "\n"

    def __repr__(self) -> str:
        return (f"AscertainmentRecord(design={self.info['design'].get('name')!r}, "
                f"n_members={self.info['n_members']}, digest={self.digest[:12]})")


def _num(x, nd: int | None = None) -> str:
    if x is None:
        return ""
    return f"{x:,.{nd}f}" if nd is not None else f"{x:.4g}"


def _icpt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_num(x)}" for k, x in v.items())
    return _num(v)


def _composition(res: AscertainmentResult, pop) -> dict:
    """Counts of the first sample stage's people at risk and of the members by sex, community
    and 5-year birth-year bin, and members with a member relative of each kind."""
    ind = pop.individuals
    U = res.universe
    first = res.design.sample[0]
    risk = res.at_risk[first]
    member = np.zeros(U.size, dtype=bool)
    for s in res.design.sample:
        member |= res.passed[s]
    out: dict = {"first_stage": first}

    def table(labels: np.ndarray) -> dict:
        t = {}
        for lv in np.unique(labels[risk | member]):
            m = labels == lv
            t[str(lv)] = {"at_risk": int((risk & m).sum()), "members": int((member & m).sum())}
        return t

    sex = np.asarray(ind.sex)[U]
    out["sex"] = table(np.where(sex == 0, "female", "male")) if sex.size else {}
    out["community"] = table(np.asarray(ind.deme)[U].astype(str))
    attrs = ind.attrs
    if "birth_year" in attrs:
        by = np.asarray(attrs["birth_year"], dtype=float)[U]
        ok = np.isfinite(by)
        lab = np.full(U.size, "unknown", dtype=object)
        lab[ok] = [f"{int(5 * (y // 5))}-{int(5 * (y // 5)) + 4}" for y in np.floor(by[ok])]
        out["birth_year"] = dict(sorted(table(lab.astype(str)).items()))
    g = np.zeros(ind.n, dtype=bool)
    g[U[member]] = True
    rel = {}
    for r in _RELATIONS:
        h = _relation_hits(pop, g, r)
        rel[r] = int((h[U[member]] > 0).sum())
    out["members_with_member_relative"] = rel
    return out


def _person_arrays(res: AscertainmentResult) -> dict:
    U = res.universe
    names = [s.name for s in res.design.stages]
    last = np.full(U.size, -1, dtype=np.int16)
    for j, nm in enumerate(names):
        last[res.passed[nm]] = j
    inc = np.full(U.size, -1, dtype=np.int16)
    for j, nm in enumerate(res.design.sample):
        inc[(inc < 0) & res.passed[nm]] = j
    out = {"universe": U.astype(np.int64), "last_stage": last, "included_by": inc}
    for nm, r in res.round_of.items():
        out[f"round__{nm}"] = r
    for nm, p in res.propensity.items():
        full = np.full(U.size, np.nan)
        full[res.at_risk[nm]] = p
        out[f"propensity__{nm}"] = full
    return out
