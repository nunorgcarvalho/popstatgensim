"""The command line: one entry point with subcommands that read and write files.

::

    python -m popstatgensim complete study.yaml [-o complete.json] [--canonical]
    python -m popstatgensim run study.yaml --out DIR [--no-population] [--overwrite]

``complete`` reads a study sheet (JSON, or YAML when PyYAML is installed; ``-`` is standard
input) and writes the complete spec (`study.complete`). ``run`` completes the study, runs it
(`study.run_study`) and writes ``spec.json``, ``cohorts.npz``, ``measurements.jsonl`` and
``population/`` into ``--out``. Errors in a spec are reported as ``error: <location>: <detail>``
with exit status 2. More subcommands (``check``) register in `build_parser`.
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
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SpecError, FileExistsError, FileNotFoundError, PopStatGenError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
