"""Reading a translation directory and running the sync and compile steps on it.

The thin layer between the files of design section 5.1 and ``checks.core.compile``, which takes
plain data and imports nothing from the rest of psgs. This module reads the YAML files (PyYAML,
imported when first used), reads the ``.tex`` and the ``.sty`` it names, and passes the three
functions compile needs (``study.complete`` and the two predicate evaluators).

::

    translation/
      document.yaml     tex, macros, conventions, tolerance, relation_sets
      symbols.yaml      symbols (and literals)
      assumptions.yaml  claims.yaml   scenarios.yaml

``document.yaml``'s ``tex`` and ``macros`` are paths relative to the directory.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .core.compile import Translation, compile_plan, make_lock, sync
from .core.synclock import LOCK_FILE, dump_lock, load_lock
from .core.texdoc import SyncReport, TexDoc

__all__ = ["yaml_loader", "load_translation", "load_tex", "sync_directory", "accept_directory", "compile_directory", "evaluators"]

_FILES = ("document", "symbols", "assumptions", "claims", "scenarios")


def yaml_loader():
    """A safe YAML loader in which only ``true`` and ``false`` are booleans.

    PyYAML implements YAML 1.1, where ``on``, ``off``, ``yes`` and ``no`` are booleans too: a
    sheet's ``assortment: {on: y}`` would read as ``{True: y}`` and a symbol's ``on:`` key would
    be lost. The translation files, and the study sheets `cli.read_sheet` reads, are read as YAML
    1.2 would read them.
    """
    import re

    import yaml

    class Loader(yaml.SafeLoader):
        pass

    tag = "tag:yaml.org,2002:bool"
    Loader.yaml_implicit_resolvers = {
        ch: [(t, rx) for t, rx in resolvers if t != tag]
        for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    Loader.add_implicit_resolver(tag, re.compile(r"^(?:true|false)$"), list("tf"))
    return Loader


def _read_yaml(path: Path) -> Any:
    try:
        import yaml
    except ImportError:
        raise RuntimeError("reading a translation needs PyYAML, which is not installed") from None
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml_loader())  # noqa: S506 (safe loader)


def load_translation(directory) -> Translation:
    """Read ``document.yaml``, ``symbols.yaml``, ``assumptions.yaml``, ``claims.yaml`` and
    ``scenarios.yaml`` of a directory, and the macros file ``document.yaml`` names. A missing
    file is an empty section (a new translation may start with a symbol table alone)."""
    directory = Path(directory)
    data: dict[str, Any] = {}
    for name in _FILES:
        path = directory / f"{name}.yaml"
        if path.exists():
            data[name] = _read_yaml(path)
    doc = data.get("document") or {}
    macros = doc.get("macros")
    if macros:
        data["macros"] = _read_macros(directory, macros)
    return Translation.from_dict(data)


def _read_macros(directory: Path, macros: Any) -> list[str]:
    paths = [macros] if isinstance(macros, str) else list(macros)
    return [(directory / p).read_text(encoding="utf-8") for p in paths]


def load_tex(translation: Translation, directory, tex_path=None) -> TexDoc:
    """The document a translation describes: ``tex_path`` if given (the user's working copy, say),
    else the ``tex`` of ``document.yaml`` relative to the directory."""
    path = Path(tex_path) if tex_path else Path(directory) / translation.document["tex"]
    return TexDoc.from_file(path)


def evaluators() -> dict[str, Any]:
    """The functions ``compile_plan`` takes: ``complete``, ``structural``, ``path_model`` and
    ``lower`` (the engine's claim lowering, which the compile step calls to validate a claim)."""
    from ..study import complete
    from . import lowering, predicates

    return {
        "complete": complete,
        "structural": lambda pred, spec: predicates.evaluate(pred, spec).to_dict(),
        "path_model": lambda pred, spec: predicates.evaluate_plain(pred, spec).to_dict(),
        "lower": lowering.lower_claim,
        "claim_traits": claim_traits,
    }


def claim_traits(plan: Any, claim: Any, spec: Mapping[str, Any]) -> set[str]:
    """The traits of ``spec`` (a complete study spec) that the requests of a claim read, by the
    engine's own lowering (none for a claim the lowering does not take, or refuses)."""
    from ..quantities import trait_reads
    from . import lowering
    from .core import expr as ex

    pop = spec.get("population") or {}
    names = [t["name"] for t in (pop.get("traits") or {}).get("traits") or ()]
    names += [a["trait"]["name"] for a in pop.get("added_traits") or ()]
    try:
        lw = lowering.lower_claim(plan, claim, spec)
    except Exception:                                  # not lowerable: the lowering check says so
        return set()
    if lw is None:
        return set()
    found: list[Any] = []
    syms: list[Any] = []

    def collect(x: Any) -> None:
        if isinstance(x, lowering.Request):
            found.append(x)
        elif isinstance(x, ex.Node):
            syms.extend(n for n in ex.walk(x) if isinstance(n, ex.Sym))
        elif isinstance(x, Mapping):
            for v in x.values():
                collect(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                collect(v)

    for f in ("lhs", "rhs", "scale", "leaves", "identity", "ensemble", "slope", "sds", "regressors"):
        collect(getattr(lw, f))
    out: set[str] = set()
    bindings = {s.id: s.bindings.get("psgs") for s in plan.symbols}
    texts = [r.request for r in found]
    for sym in syms:
        if sym.trait in names:
            out.add(sym.trait)
        if isinstance(bindings.get(sym.name), str):
            texts.append(bindings[sym.name])
    for text in texts:
        try:
            out |= trait_reads(text, names)
        except (ValueError, KeyError, TypeError):
            # arithmetic over statistics (``var(y.g) / var(z.g)``) is not one request: read the
            # words; an invalid request is reported when it runs
            if isinstance(text, str):
                out |= {n for n in names if re.search(rf"(?<![\w.]){re.escape(n)}(?![\w])|\b{re.escape(n)}\.", text)}
    return out


def sync_directory(directory, tex_path=None, lock_path=None) -> SyncReport:
    """The sync report of a translation directory against its document. If the directory has a
    ``sync.lock`` (or ``lock_path`` names one), the report also says what changed since it."""
    t = load_translation(directory)
    lock_file = Path(lock_path) if lock_path else Path(directory) / LOCK_FILE
    lock = load_lock(lock_file.read_text(encoding="utf-8")) if lock_file.exists() else None
    return sync(t, load_tex(t, directory, tex_path), lock=lock)


def accept_directory(directory, tex_path=None, lock_path=None) -> tuple[Path, dict[str, Any]]:
    """Write the sync lock of a translation directory against its document (the document as it is
    now is what later changes are measured from) and return its path and content. The file is
    deterministic: the same document and translation give the same bytes."""
    t = load_translation(directory)
    lock = make_lock(t, load_tex(t, directory, tex_path))
    path = Path(lock_path) if lock_path else Path(directory) / LOCK_FILE
    path.write_text(dump_lock(lock), encoding="utf-8")
    return path, lock


def compile_directory(directory, tex_path=None, commit: str | None = None) -> dict[str, Any]:
    """Compile a translation directory into the plan JSON (a dict); see ``checks.core.compile``."""
    t = load_translation(directory)
    return compile_plan(t, load_tex(t, directory, tex_path), commit=commit, **evaluators())
