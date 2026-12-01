"""The command line: one entry point with subcommands that read and write files.

::

    python -m popstatgensim complete study.yaml [-o complete.json] [--canonical]
    python -m popstatgensim run study.yaml --out DIR [--no-population] [--overwrite]
    python -m popstatgensim check sync DIR [--tex FILE] [--strict] [--json]
    python -m popstatgensim check compile DIR [--tex FILE] -o plan.json [--commit SHA]

``complete`` reads a study sheet (JSON, or YAML when PyYAML is installed; ``-`` is standard
input) and writes the complete spec (`study.complete`). ``run`` completes the study, runs it
(`study.run_study`) and writes ``spec.json``, ``cohorts.npz``, ``measurements.jsonl`` and
``population/`` into ``--out``. Errors in a spec are reported as ``error: <location>: <detail>``
with exit status 2.

``check sync`` compares a translation directory (design section 5.1) with the ``.tex`` it
describes (read only) and lists what fell out of step; it exits 1 when a finding fails
(stale anchor, changed equation, unknown symbol, unparsable equation, malformed entry), and with
``--strict`` also for a coverage warning. ``check compile`` writes the compiled plan JSON. More
``check`` subcommands register in `build_parser`.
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
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: not valid YAML ({e})") from None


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
    print(f"ran {pop.n_generations} generations of {pop.n} individuals (seed {pop.seed}), "
          f"{len(result.cohorts)} cohorts, {len(result.measurements)} measurement records -> {out}",
          file=sys.stderr)
    return 0


def _check_sync(args) -> int:
    from .checks.core.compile import CompileError
    from .checks.core.texdoc import TexError
    from .checks.translation import sync_directory

    try:
        report = sync_directory(args.directory, args.tex)
    except (CompileError, TexError) as e:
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m popstatgensim", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("complete", help="write the complete spec of a study sheet")
    c.add_argument("spec", help="study sheet (JSON or YAML file, or - for standard input)")
    c.add_argument("-o", "--output", help="output file (default: standard output)")
    c.add_argument("--canonical", action="store_true",
                   help="write canonical JSON (the form that is hashed) instead of indented JSON")
    c.set_defaults(func=_complete)
    r = sub.add_parser("run", help="run a study and write its artifacts and measurement records")
    r.add_argument("spec", help="study sheet or complete spec (JSON or YAML file, or -)")
    r.add_argument("--out", required=True, help="output directory")
    r.add_argument("--no-population", action="store_true", help="do not save the population")
    r.add_argument("--overwrite", action="store_true", help="replace a non-empty output directory")
    r.set_defaults(func=_run)
    ck = sub.add_parser("check", help="assumption and approximation checks (translation, plan)")
    cs = ck.add_subparsers(dest="check_command", required=True)
    sy = cs.add_parser("sync", help="report what fell out of step between a translation and its .tex")
    sy.add_argument("directory", help="the translation directory (document.yaml, symbols.yaml, ...)")
    sy.add_argument("--tex", help="the .tex to read (default: document.yaml's `tex`)")
    sy.add_argument("--strict", action="store_true", help="coverage warnings fail too")
    sy.add_argument("--json", action="store_true", help="write the report as JSON")
    sy.set_defaults(func=_check_sync)
    co = cs.add_parser("compile", help="write the compiled plan JSON of a translation")
    co.add_argument("directory", help="the translation directory")
    co.add_argument("--tex", help="the .tex to read (default: document.yaml's `tex`)")
    co.add_argument("-o", "--output", help="output file (default: standard output)")
    co.add_argument("--commit", help="the document's commit, recorded in the plan")
    co.set_defaults(func=_check_compile)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SpecError, FileExistsError, FileNotFoundError, PopStatGenError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
