"""The command line: one entry point with subcommands that read and write files.

::

    python -m popstatgensim complete study.yaml [-o complete.json] [--canonical] [--profiles-root DIR]
    python -m popstatgensim run study.yaml --out DIR [--no-population] [--overwrite] [--profiles-root DIR]
    python -m popstatgensim profiles list [--kind KIND] [--all] [--json]
    python -m popstatgensim profiles show REF [--json]
    python -m popstatgensim profiles check POP ASC_REF [--json]
    python -m popstatgensim profiles catalog [-o docs/profiles/catalog.md]
    python -m popstatgensim profiles validate
    python -m popstatgensim profiles fit SHEET_OR_REF [--knob K=T] [--secant K=T] [--outer K=V,V] ...
        [-o record.json] [--save ROOT NAME@VERSION] [--profiles-root DIR]
    python -m popstatgensim check sync DIR [--tex FILE] [--lock FILE] [--strict] [--json] [--accept]
    python -m popstatgensim check compile DIR [--tex FILE] -o plan.json [--commit SHA]
    python -m popstatgensim check plan plan.json [--scale toy] -o requirements.json [--labels labels.jsonl]
    python -m popstatgensim check labels requirements.json [--plan plan.json] -o labels.jsonl
    python -m popstatgensim check run plan.json [--scale toy] [--jobs N] --out DIR [--strict]
    python -m popstatgensim check judge plan.json --requirements R --measurements M... -o results.jsonl
    python -m popstatgensim check report plan.json results/*.jsonl -o report/ [--macros macros.sty]
    python -m popstatgensim check panel plan.json [results/*.jsonl] -o panel.json [--report-href DIR_OR_URL]

``complete`` reads a study sheet (JSON, or YAML when PyYAML is installed; ``-`` is standard
input) and writes the complete spec (`study.complete`). ``run`` completes the study, runs it
(`study.run_study`) and writes ``spec.json``, ``cohorts.npz``, ``measurements.jsonl`` and
``population/`` into ``--out``. Errors in a spec are reported as ``error: <location>: <detail>``
with exit status 2.

``profiles`` reads the profile registry (`popstatgensim.profiles`): ``list`` the profiles, their
versions with status, and the default; ``show`` one profile or target set (a reference with its
kind, ``simulation:ukb_like@3``; without ``@k`` the default version) as markdown, or its
`describe` dict with ``--json``; ``check`` the compatibility of an ascertainment profile with a
population (a directory written by ``Population.save`` or a population profile reference), exit
status 1 on a hard mismatch; ``catalog`` writes the generated catalog page; ``validate`` checks
the whole registry (exit 1 on a problem); ``fit`` refits a simulation profile with the fit driver
(`profiles.fit.fit`), from a fit sheet (`profiles.fit.read_fit_sheet`: the study sheet's
``simulation`` block, the population's slots and a ``fit`` block of the driver's keywords) or
from a reference and flags (flags override the sheet), writes the fit record (``-o``) and with
``--save ROOT NAME@VERSION`` a draft simulation profile under the registry root ``ROOT``. Study
sheets name profiles with ``population.profile``, ``cohorts.<name>.ascertain.profile`` and
``simulation``, which ``complete`` and ``run`` expand (`profiles.study`). ``--profiles-root DIR``
(repeatable) adds a registry root to the package's, e.g. one a refit was saved to, for
``complete``, ``run`` and ``profiles``.

``check sync`` compares a translation directory (design section 5.1) with the ``.tex`` it
describes (read only) and lists what fell out of step; it exits 1 when a finding fails
(stale anchor, changed equation, unknown symbol, unparsable equation, malformed entry), and with
``--strict`` also for a coverage warning. With a ``sync.lock`` in DIR (or ``--lock FILE``) it also
reports what changed in the ``.tex`` since the lock was accepted (``changed_statement``,
``reordered``); ``--accept`` writes the lock from the document as it is now (and reports nothing
else), the only way the lock is written. ``check compile`` writes the compiled plan JSON.

``check plan`` writes the studies a compiled plan needs at a scale (`checks.engine`,
``psgs.requirements/1``: the plan's digest and, per study, its complete spec, its digest and the
roles it serves: scenario, replicate and sweep value).
``check plan --labels FILE`` also writes the labels of those studies for the simmgr dashboard
(`checks.sidecars`, ``simmgr.labels/1``: scenario, replicate and sweep from each study's roles, and the
scenario and sweep titles of the plan, matched by the study's digest); ``check labels`` does the same from a requirements file already written.
``check report`` writes the verification report (`checks.report`) from a plan and result records.
``check panel`` writes the verification panel for the dashboard (``simmgr.panel/1``) from a plan and result
records (none: a plan not yet run); ``--report-href`` is where the report was written (a directory or a URL),
which the panel links to.
``check run`` plans, runs the studies with the local executor and judges them, writing
``requirements.json``, ``measurements.jsonl`` (the records, and a ``psgs.measurement_error/1`` line
for each request that could not be served) and ``results.jsonl`` into ``--out``. ``check judge`` judges stored measurement records
(for example exported by simmgr, with its error lines) against the requirements they were run from. Both print counts
by verdict and exit 1 when a result is an error, a diagnosis a discrepancy, or an assumption
violated where the plan expected it to hold (``--strict``: also when a result is inconclusive).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core.errors import PopStatGenError, SpecError

__all__ = ["main", "build_parser", "read_sheet"]


def read_sheet(path: str) -> dict:
    """Read a sheet from a JSON or YAML file (``-``: standard input; JSON is tried first)."""
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    if path == "-" or Path(path).suffix.lower() not in (".yaml", ".yml"):
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            if path != "-":
                raise SpecError(f"{path}: not valid JSON ({e})") from None
    try:
        import yaml
    except ImportError:
        raise SpecError(f"{path}: reading YAML needs PyYAML, which is not installed; give JSON "
                        "or install PyYAML") from None
    from .core.yamlio import yaml_loader

    try:
        # YAML 1.2 booleans (only true and false): `assortment: {on: y}` must not become {True: y}
        return yaml.load(text, Loader=yaml_loader())  # noqa: S506 (a safe loader)
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: not valid YAML ({e})") from None


class _roots:
    """``with _roots(args):`` reads the profiles from the package's registry and the
    ``--profiles-root`` directories."""

    def __init__(self, args):
        self.roots = list(getattr(args, "profiles_root", None) or ())
        self._cm = None

    def __enter__(self):
        if self.roots:
            from .profiles import Registry, use_registry

            self._cm = use_registry(Registry(self.roots))
            self._cm.__enter__()
        return self

    def __exit__(self, *exc):
        if self._cm is not None:
            return self._cm.__exit__(*exc)
        return False


def _complete(args) -> int:
    from .study import canonical_json, complete

    done = complete(read_sheet(args.spec))
    text = canonical_json(done) if args.canonical else json.dumps(done, indent=2, sort_keys=True)
    if args.output in (None, "-"):
        print(text)
    else:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


def _run(args) -> int:
    from .study import run_study

    result = run_study(read_sheet(args.spec))
    out = result.write(args.out, population=not args.no_population, overwrite=args.overwrite)
    pop = result.population
    print(f"ran {pop.n_generations} generations of {pop.n_latest} individuals (seed {pop.seed}), "
          f"{len(result.cohorts)} cohorts, {len(result.measurements)} measurement records -> {out}",
          file=sys.stderr)
    return 0


def _profiles_list(args) -> int:
    from . import profiles
    from .profiles.catalog import list_markdown

    rows = profiles.list(args.kind, include_retired=args.all)
    print(json.dumps(rows, indent=2) if args.json else list_markdown(rows))
    return 0


def _profile_ref(text: str):
    """A kind-qualified reference; a bare name is read as the one kind that has it."""
    from . import profiles
    from .profiles import ProfileError, Ref

    if ":" in text:
        return Ref.parse(text)
    name = text.split("@")[0]
    kinds = [k for k in profiles.KINDS if profiles.registry().versions(k, name)]
    if len(kinds) != 1:
        found = ", ".join(f"{k}:{text}" for k in kinds) or "none"
        raise ProfileError(f"{text!r} names no kind; write it with its kind (found: {found})")
    return Ref.parse(text, kinds[0])


def _profiles_show(args) -> int:
    from . import profiles
    from .profiles.catalog import summary

    obj = profiles.get(_profile_ref(args.ref))
    if args.json:
        d = obj.describe() if hasattr(obj, "describe") else {
            "ref": str(obj.ref), "status": obj.status, "description": obj.description,
            "digest": obj.digest, "entries": [e.to_dict() for e in obj]}
        print(json.dumps(d, indent=2, default=str))
    else:
        print(summary(obj), end="")
    return 0


def _profiles_check(args) -> int:
    from . import profiles

    if Path(args.population).is_dir():
        from .simulation.population import Population

        pop = Population.load(args.population)
    else:
        pop = profiles.population(args.population)
    asc = profiles.ascertainment(args.ascertainment)
    report = profiles.check(pop, asc)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"{asc.label} against {report.against}: "
              f"{'hard mismatch' if report.hard else 'compatible'}")
        for f in report.findings:
            print(f"  {f.level:4}  {f.feature}: {f.reason}")
    return 1 if report.hard else 0


def _profiles_catalog(args) -> int:
    from .profiles.catalog import catalog_markdown

    text = catalog_markdown()
    if args.output in (None, "-"):
        print(text, end="")
    else:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


def _profiles_validate(args) -> int:
    from . import profiles

    problems = profiles.registry().validate(raise_on_problem=False)
    for p in problems:
        print(p)
    if not problems:
        print("the profile registry is sound", file=sys.stderr)
    return 1 if problems else 0


def _pairs(items, what: str) -> dict:
    """``["K=V", ...]`` as ``{K: V}`` with V read as YAML (``0.1``, ``[0.1, 0.2]``, ``deg2+3``)."""
    import yaml

    out = {}
    for item in items or ():
        k, sep, v = item.partition("=")
        if not sep or not k:
            raise SpecError(f"{what}: expected NAME=VALUE, got {item!r}")
        out[k] = yaml.safe_load(v)
    return out


def _ints(text: str | None, what: str):
    if text is None:
        return None
    try:
        return [int(x) for x in str(text).split(",") if x.strip()]
    except ValueError:
        raise SpecError(f"{what}: expected integers separated by commas, got {text!r}") from None


def _profiles_fit(args) -> int:
    from .profiles.fit import fit_sheet

    if Path(args.sheet).is_file():
        sheet = read_sheet(args.sheet)
    elif ":" in args.sheet or "@" in args.sheet:
        sheet = {"simulation": {"ref": args.sheet}}
    else:
        raise SpecError(f"{args.sheet}: no such fit sheet, and not a simulation reference")
    sheet = dict(sheet)
    sim = dict(sheet.get("simulation") or {})
    f = dict(sheet.get("fit") or {})
    if args.n_cohort is not None:
        sim["n_cohort"] = args.n_cohort
        f.pop("n_per_generation", None)
    if args.n_per_generation is not None:
        f["n_per_generation"] = args.n_per_generation
        sim.pop("n_cohort", None)
    for key, flag in (("knobs", args.knob), ("secant", args.secant)):
        if flag:
            f[key] = {**(f.get(key) or {}), **{k: str(v) for k, v in
                                               _pairs(flag, "--" + key.rstrip("s")).items()}}
    if args.outer:
        vals = _pairs(args.outer, "--outer")
        f["outer"] = {**(f.get("outer") or {}),
                      **{k: v if isinstance(v, list) else [v] for k, v in vals.items()}}
    if args.bound:
        f["bounds"] = {**(f.get("bounds") or {}), **_pairs(args.bound, "--bound")}
    if args.outer_target:
        f["outer_targets"] = list(args.outer_target)
    if args.targets:
        f["targets"] = list(args.targets)
    for key in ("seed", "iters", "rounds", "nverify", "verify_seed", "damp", "classify",
                "classify_verify"):
        v = getattr(args, key)
        if v is not None:
            f[key] = v
    for key in ("seeds", "secant_seeds"):
        v = _ints(getattr(args, key), "--" + key.replace("_", "-"))
        if v is not None:
            f[key] = v
    if args.no_king_correction:
        f["king_correction"] = False
    if args.slot:
        sheet["population"] = {**(sheet.get("population") or {}),
                               **_pairs(args.slot, "--slot")}
    if args.save:
        root, name_version = args.save
        name, sep, version = name_version.partition("@")
        if not sep or not version.isdigit():
            raise SpecError(f"--save: expected ROOT NAME@VERSION, got {name_version!r}")
        sheet["save"] = {"root": root, "name": name, "version": int(version)}
        if args.description:
            sheet["save"]["description"] = args.description
    sheet["simulation"], sheet["fit"] = sim, f
    log = None if args.quiet else (lambda m: print(m, file=sys.stderr))
    rec, saved = fit_sheet(sheet, log=log, out=args.output)
    if not (args.output or sheet.get("out")):
        print(json.dumps(rec.to_dict(), indent=1))
    else:
        print(f"wrote the fit record {args.output or sheet.get('out')}", file=sys.stderr)
    if saved:
        print(f"saved the draft profile {saved[0]} and its record {saved[1]}", file=sys.stderr)
    return 0


def _add_profiles_commands(sub) -> None:
    pr = sub.add_parser("profiles", help="the profile registry: list, show, check, catalog")
    ps = pr.add_subparsers(dest="profiles_command", required=True)
    ls = ps.add_parser("list", help="list the profiles, their versions and defaults")
    ls.add_argument("--kind", choices=["population", "ascertainment", "simulation", "targets"])
    ls.add_argument("--all", action="store_true", help="include retired versions")
    ls.add_argument("--json", action="store_true", help="write the rows as JSON")
    ls.set_defaults(func=_profiles_list)
    sh = ps.add_parser("show", help="show one profile or target set")
    sh.add_argument("ref", help="a reference with its kind, e.g. simulation:ukb_like@3")
    sh.add_argument("--json", action="store_true", help="write its describe() dict as JSON")
    sh.set_defaults(func=_profiles_show)
    ch = ps.add_parser("check", help="compatibility of an ascertainment profile with a population")
    ch.add_argument("population", help="a saved population directory, or a population profile "
                                       "reference")
    ch.add_argument("ascertainment", help="an ascertainment profile reference")
    ch.add_argument("--json", action="store_true", help="write the report as JSON")
    ch.set_defaults(func=_profiles_check)
    ca = ps.add_parser("catalog", help="write the generated catalog page")
    ca.add_argument("-o", "--output", help="output file (default: standard output)")
    ca.set_defaults(func=_profiles_catalog)
    va = ps.add_parser("validate", help="check every document of the registry")
    va.set_defaults(func=_profiles_validate)
    fi = ps.add_parser("fit", help="refit a simulation profile and write its fit record")
    fi.add_argument("sheet", help="a fit sheet (JSON or YAML: simulation, population slots, fit, "
                                  "save, out), or a simulation reference")
    fi.add_argument("--n-per-generation", type=int, help="population size per generation")
    fi.add_argument("--n-cohort", type=int, help="size the population from the yield instead")
    fi.add_argument("--knob", action="append", metavar="K=TARGET", help="an inner knob")
    fi.add_argument("--secant", action="append", metavar="K=TARGET",
                    help="a secant knob (an ascertainment field or a post-build population "
                         "parameter such as later_move.prob)")
    fi.add_argument("--outer", action="append", metavar="K=[V,...]",
                    help="a population parameter's grid")
    fi.add_argument("--outer-target", action="append", metavar="T",
                    help="a target that chooses among the outer points")
    fi.add_argument("--targets", action="append", metavar="REF", help="a target set reference "
                    "(default: the simulation profile's)")
    fi.add_argument("--bound", action="append", metavar="K=[LO,HI]", help="a knob's bounds")
    fi.add_argument("--slot", action="append", metavar="NAME=VALUE",
                    help="a population slot, VALUE as YAML (genome={kind: uniform, n_sites: 100})")
    fi.add_argument("--seed", type=int, help="the population seed")
    fi.add_argument("--seeds", help="sampling seeds of the inner fit (1,2,3)")
    fi.add_argument("--secant-seeds", help="sampling seeds of the secant steps")
    fi.add_argument("--iters", type=int)
    fi.add_argument("--rounds", type=int)
    fi.add_argument("--damp", type=float)
    fi.add_argument("--nverify", type=int, help="verification cohorts")
    fi.add_argument("--verify-seed", type=int)
    fi.add_argument("--classify")
    fi.add_argument("--classify-verify")
    fi.add_argument("--no-king-correction", action="store_true")
    fi.add_argument("-o", "--output", help="write the record here (default: the sheet's out, "
                                           "else standard output)")
    fi.add_argument("--save", nargs=2, metavar=("ROOT", "NAME@VERSION"),
                    help="save the refit as a draft simulation profile under a registry root")
    fi.add_argument("--description", help="the saved profile's description")
    fi.add_argument("--quiet", action="store_true", help="no progress on standard error")
    fi.set_defaults(func=_profiles_fit)
    for p in (ls, sh, ch, ca, va, fi):
        p.add_argument("--profiles-root", action="append", metavar="DIR",
                       help="an extra profile registry root (repeatable)")


def _check_sync(args) -> int:
    from .checks.core.compile import CompileError
    from .checks.core.texdoc import TexError
    from .checks.core.synclock import LockError
    from .checks.translation import accept_directory, sync_directory

    try:
        if args.accept:
            path, lock = accept_directory(args.directory, args.tex, args.lock)
            print(f"wrote {path}: {len(lock['anchors'])} anchors", file=sys.stderr)
            return 0
        report = sync_directory(args.directory, args.tex, args.lock)
    except (CompileError, TexError, LockError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format())
    return 0 if report.ok(strict=args.strict) else 1


def _check_compile(args) -> int:
    from .checks.core.compile import CompileError
    from .checks.core.texdoc import TexError
    from .checks.translation import compile_directory

    try:
        plan = compile_directory(args.directory, args.tex, args.commit)
    except CompileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except TexError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(plan, indent=2, allow_nan=False)
    if args.output in (None, "-"):
        print(text)
    else:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


# -- check: plan, run, judge (the check engine) ---------------------------------------------------

def _read_jsonl(paths) -> list[dict]:
    out = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, records) -> None:
    from .checks.core.records import to_json

    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(to_json(r) + "\n")


def _summarize(results) -> str:
    from collections import Counter

    counts = Counter(r.verdict.value for r in results)
    lines = ["results: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    for r in results:
        d = r.diagnosis.value if r.diagnosis is not None else None
        notable = (r.verdict.value in ("error", "inconclusive", "violated") or d == "discrepancy"
                   or "unexpected_violation" in r.flags or "structural_measured_conflict" in r.flags)
        if notable:
            why = r.reason or (r.messages[0] if r.messages else "")
            lines.append(f"  {r.subject['type']} {r.subject['id']} [{r.check.value}, "
                         f"{r.scenario}]: {r.verdict.value}" + (f", {d}" if d else "")
                         + (f" ({why})" if why else ""))
    return "\n".join(lines)


def _check_engine(args):
    from .checks.core.judge import JudgeError
    from .checks.engine import Engine, EngineError

    try:
        return Engine(read_sheet(args.plan), args.scale)
    except (EngineError, JudgeError, KeyError) as e:
        raise SpecError(f"{args.plan}: {e}") from None


def _show_requests(eng, claim: str | None) -> str:
    """The quantity requests the claims lower to (`Engine.lowered`), as text."""
    from .checks.engine import EngineError

    try:
        entries = eng.lowered(None if claim in (None, "all") else claim)
    except EngineError as e:
        raise SpecError(str(e)) from None
    lines: list[str] = []
    for e in entries:
        head = f"{e['claim']} [{e['scenario']}, {e['form'] or 'as written'}]"
        lines.append(head + (f": cannot run, {e['problem']}" if e["problem"] else ""))
        for r in e["requests"]:
            on = f"  on {json.dumps(r['on'], sort_keys=True)}" if r["on"] else ""
            lines.append(f"    {r['id']}  {r['text']}{on}")
    return "\n".join(lines)


def _check_plan(args) -> int:
    from .checks.engine import requirements_to_dict

    eng = _check_engine(args)
    if args.show_requests is not None:
        print(_show_requests(eng, args.show_requests))
        return 0
    text = json.dumps(requirements_to_dict(eng.requirements(), args.scale, eng.plan_digest), indent=1)
    if args.output in (None, "-"):
        print(text)
    else:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if args.labels:
        from .checks.sidecars import label_rows, labels_text

        reqs = requirements_to_dict(eng.requirements(), args.scale, eng.plan_digest)
        Path(args.labels).write_text(labels_text(label_rows(reqs, eng.raw)), encoding="utf-8")
    return 0


def _check_labels(args) -> int:
    from .checks.engine import EngineError, requirements_from_dict
    from .checks.sidecars import label_rows, labels_text

    req = read_sheet(args.requirements)
    try:
        requirements_from_dict(req)               # the schema and the study entries, as `check judge` reads them
    except (EngineError, KeyError) as e:
        raise SpecError(f"{args.requirements}: {e}") from None
    plan = None
    if args.plan:
        plan = read_sheet(args.plan)
        if plan.get("schema") != "psgs.plan/1":
            raise SpecError(f"{args.plan}: not a compiled plan (psgs.plan/1)")
    text = labels_text(label_rows(req, plan))
    if args.output in (None, "-"):
        sys.stdout.write(text)
    else:
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


def _check_panel(args) -> int:
    from .checks.report import load_records
    from .checks.sidecars import build_panel

    plan = read_sheet(args.plan)
    if plan.get("schema") != "psgs.plan/1":
        raise SpecError(f"{args.plan}: not a compiled plan (psgs.plan/1)")
    try:
        records, skipped = load_records(args.results)
        panel = build_panel(plan, records, report_href=args.report_href, reader_href=args.reader_href,
                            updated_at=args.updated_at, title=args.title)
    except (OSError, ValueError) as e:
        raise SpecError(f"panel: {e}") from None
    text = json.dumps(panel, indent=1, ensure_ascii=False) + "\n"
    if args.output in (None, "-"):
        sys.stdout.write(text)
    else:
        Path(args.output).write_text(text, encoding="utf-8")
    left = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(skipped.items()) if v)
    print(f"panel: {len(records)} results" + (f" (left out: {left})" if left else ""), file=sys.stderr)
    return 0


def _check_run(args) -> int:
    from .checks.engine import exit_status, requirements_to_dict
    from .checks.executors import LocalExecutor

    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out} is not empty; pass --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    from .checks.codeversion import CodeChanged, check_unchanged, code_version

    start = code_version(refresh=True)                # the tree as the run starts
    eng = _check_engine(args)
    studies = eng.requirements()
    (out / "requirements.json").write_text(
        json.dumps(requirements_to_dict(studies, args.scale, eng.plan_digest), indent=1) + "\n",
        encoding="utf-8")
    run = LocalExecutor(jobs=args.jobs).run([s.spec for s in studies])
    _write_jsonl(out / "measurements.jsonl", [*run.records, *run.errors])   # errors beside records
    try:                                              # one run, one version of the code
        check_unchanged(start, run.records)
    except CodeChanged as e:
        raise SpecError(f"check run: {e}; the measurements are in {out / 'measurements.jsonl'}, "
                        "no results were judged") from None
    results = eng.judge(run, studies)
    _write_jsonl(out / "results.jsonl", results)
    print(f"{len(studies)} studies, {len(run.records)} measurement records, {len(run.errors)} "
          f"errors, {len(results)} results -> {out}", file=sys.stderr)
    print(_summarize(results))
    return exit_status(results, strict=args.strict)


def _check_judge(args) -> int:
    from .checks.engine import EngineError, exit_status, requirements_from_dict

    req = read_sheet(args.requirements)
    try:
        studies, scale = requirements_from_dict(req)
    except (EngineError, KeyError) as e:
        raise SpecError(f"{args.requirements}: {e}") from None
    args.scale = scale
    eng = _check_engine(args)
    if req.get("plan") not in (None, eng.plan_digest):
        print("note: the plan differs from the one the requirements were made from; studies are "
              "matched to checks by scenario and sweep name, and a request the plan no longer "
              "makes is not judged", file=sys.stderr)
    from .checks.executors import expand_result_row

    # records and error lines, or simmgr's result rows (`simmgr export-results`) around them
    results = eng.judge([x for r in _read_jsonl(args.measurements) for x in expand_result_row(r)], studies)
    if args.output in (None, "-"):
        from .checks.core.records import to_json

        for r in results:
            print(to_json(r))
    else:
        _write_jsonl(Path(args.output), results)
    print(_summarize(results), file=sys.stderr)
    return exit_status(results, strict=args.strict)


def _check_report(args) -> int:
    from .checks.report import write_report

    plan = read_sheet(args.plan)
    if plan.get("schema") != "psgs.plan/1":
        raise SpecError(f"{args.plan}: not a compiled plan (psgs.plan/1)")
    try:
        info = write_report(plan, args.results, args.output, args.macros or (), args.title)
    except (OSError, ValueError) as e:
        raise SpecError(f"report: {e}") from None
    skipped = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(info["skipped"].items()) if v)
    print(f"report: {info['records']} results -> {info['dir']}" + (f" (left out: {skipped})" if skipped else ""),
          file=sys.stderr)
    return 0


def _add_check_engine_commands(cs) -> None:
    """``check plan``, ``check run`` and ``check judge`` (the check engine)."""
    pl = cs.add_parser("plan", help="write the studies a compiled plan needs (requirements)")
    pl.add_argument("plan", help="compiled plan (psgs.plan/1, JSON)")
    pl.add_argument("--scale", default="toy", help="scenario scale (default: toy)")
    pl.add_argument("-o", "--output", help="output file (default: standard output)")
    pl.add_argument("--show-requests", nargs="?", const="all", metavar="CLAIM",
                    help="print the quantity requests the claims lower to (one claim, or all) "
                         "instead of the requirements")
    pl.add_argument("--labels", metavar="FILE",
                    help="also write the studies' labels for the simmgr dashboard (simmgr.labels/1, "
                         "JSON lines: scenario, replicate and sweep from the roles)")
    pl.set_defaults(func=_check_plan)
    lb = cs.add_parser("labels", help="write the dashboard labels (simmgr.labels/1) of a requirements file")
    lb.add_argument("requirements", help="requirements file (psgs.requirements/1), from `check plan`")
    lb.add_argument("--plan", help="the compiled plan (psgs.plan/1): adds the scenario and sweep titles as labels")
    lb.add_argument("-o", "--output", help="output file (default: standard output)")
    lb.set_defaults(func=_check_labels)
    ru = cs.add_parser("run", help="plan, run with the local executor, and judge")
    ru.add_argument("plan", help="compiled plan (psgs.plan/1, JSON)")
    ru.add_argument("--scale", default="toy", help="scenario scale (default: toy)")
    ru.add_argument("--jobs", type=int, default=1, help="processes for the studies (default 1)")
    ru.add_argument("--out", required=True, help="output directory")
    ru.add_argument("--overwrite", action="store_true", help="replace a non-empty output directory")
    ru.add_argument("--strict", action="store_true", help="an inconclusive result fails too")
    ru.set_defaults(func=_check_run)
    ju = cs.add_parser("judge", help="judge stored measurement records")
    ju.add_argument("plan", help="compiled plan (psgs.plan/1, JSON)")
    ju.add_argument("--requirements", required=True, help="requirements.json the studies came from")
    ju.add_argument("--measurements", nargs="+", required=True,
                    help="measurement records and error lines (JSON lines)")
    ju.add_argument("-o", "--output", help="results file (JSON lines; default: standard output)")
    ju.add_argument("--strict", action="store_true", help="an inconclusive result fails too")
    ju.set_defaults(func=_check_judge)
    rp = cs.add_parser("report", help="write the verification report (HTML, report.md, results.json, reader.json)")
    rp.add_argument("plan", help="compiled plan (psgs.plan/1, JSON)")
    rp.add_argument("results", nargs="+",
                    help="result records (psgs.check_result/1 JSON lines), from any tool; a directory "
                         "contributes its .jsonl and .json files")
    rp.add_argument("-o", "--output", required=True, help="output directory (index.html, report.md, results.json, reader.json)")
    rp.add_argument("--macros", action="append", help="a macros .sty or .tex for the math (repeatable); "
                                                      "the plan's own macros are used too")
    rp.add_argument("--title", default="Verification report", help="page title")
    rp.set_defaults(func=_check_report)
    pn = cs.add_parser("panel", help="write the verification panel for the simmgr dashboard (simmgr.panel/1)")
    pn.add_argument("plan", help="compiled plan (psgs.plan/1, JSON)")
    pn.add_argument("results", nargs="*",
                    help="result records (psgs.check_result/1 JSON lines); none describes a plan not yet run; "
                         "a directory contributes its .jsonl and .json files")
    pn.add_argument("-o", "--output", help="output file (default: standard output)")
    pn.add_argument("--report-href", metavar="DIR_OR_URL",
                    help="where `check report` wrote the report (a directory or URL, written into the panel "
                         "as given): the panel links to its index.html and reader.json, and each item of "
                         "its attention table to the item's card")
    pn.add_argument("--reader-href", metavar="URL", help="the address of the web reader, for a link")
    pn.add_argument("--updated-at", metavar="TIME", help="the panel's updated_at (default: now, UTC)")
    pn.add_argument("--title", default="Verification", help="panel title")
    pn.set_defaults(func=_check_panel)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m popstatgensim", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("complete", help="write the complete spec of a study sheet")
    c.add_argument("spec", help="study sheet (JSON or YAML file, or - for standard input)")
    c.add_argument("-o", "--output", help="output file (default: standard output)")
    c.add_argument("--canonical", action="store_true",
                   help="write canonical JSON (the form that is hashed) instead of indented JSON")
    c.add_argument("--profiles-root", action="append", metavar="DIR",
                   help="an extra profile registry root (repeatable), e.g. a saved refit's")
    c.set_defaults(func=_complete)
    r = sub.add_parser("run", help="run a study and write its artifacts and measurement records")
    r.add_argument("spec", help="study sheet or complete spec (JSON or YAML file, or -)")
    r.add_argument("--out", required=True, help="output directory")
    r.add_argument("--no-population", action="store_true", help="do not save the population")
    r.add_argument("--overwrite", action="store_true", help="replace a non-empty output directory")
    r.add_argument("--profiles-root", action="append", metavar="DIR",
                   help="an extra profile registry root (repeatable)")
    r.set_defaults(func=_run)
    _add_profiles_commands(sub)
    ck = sub.add_parser("check", help="assumption and approximation checks (translation, plan)")
    cs = ck.add_subparsers(dest="check_command", required=True)
    sy = cs.add_parser("sync", help="report what fell out of step between a translation and its .tex")
    sy.add_argument("directory", help="the translation directory (document.yaml, symbols.yaml, ...)")
    sy.add_argument("--tex", help="the .tex to read (default: document.yaml's `tex`)")
    sy.add_argument("--strict", action="store_true", help="coverage warnings fail too")
    sy.add_argument("--json", action="store_true", help="write the report as JSON")
    sy.add_argument("--lock", help="the sync lock (default: DIR/sync.lock, if it exists)")
    sy.add_argument("--accept", action="store_true",
                    help="write the sync lock from the .tex as it is now, and nothing else")
    sy.set_defaults(func=_check_sync)
    co = cs.add_parser("compile", help="write the compiled plan JSON of a translation")
    co.add_argument("directory", help="the translation directory")
    co.add_argument("--tex", help="the .tex to read (default: document.yaml's `tex`)")
    co.add_argument("-o", "--output", help="output file (default: standard output)")
    co.add_argument("--commit", help="the document's commit, recorded in the plan")
    co.set_defaults(func=_check_compile)
    _add_check_engine_commands(cs)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with _roots(args):
            return args.func(args)
    except (SpecError, FileExistsError, FileNotFoundError, PopStatGenError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
