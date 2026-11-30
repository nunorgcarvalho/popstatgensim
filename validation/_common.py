"""Shared plumbing for the validation scripts: arguments, replicate summaries, checks, output.

Every script builds a list of `Check` rows (one per quantity compared), prints them as a
markdown table, writes ``<name>.json`` and ``<name>.md`` to ``--out`` and exits 1 if any check
fails. A check has one of three kinds:

``agree``
    simulation and theory (or truth) should agree; it passes when
    ``|measured - predicted| <= z_tol * se`` (``se`` from the replicate spread, or from the
    estimator when there is one replicate), with an optional absolute floor ``atol`` for
    quantities whose replicate SE can be accidentally tiny.
``bias``
    a known bias that the script documents; it passes when the sign of
    ``measured - predicted`` is the stated one and it is at least ``z_tol`` SE from zero
    (``direction=+1`` or ``-1``), or for ``direction=0`` always (reported only).
``info``
    a number reported for the reader with no verdict.

Run a script as ``PYTHONPATH=src python validation/<script>.py --size toy`` (seconds) or
``--size full`` (the sizes the report quotes; minutes on 4 cores).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np


def parse_args(description: str, default_reps: dict[str, int] | None = None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--size", choices=("toy", "full"), default="toy")
    p.add_argument("--reps", type=int, default=None, help="replicates (default per size)")
    p.add_argument("--seed", type=int, default=1, help="seed of the first replicate")
    p.add_argument("--out", default=None, help="directory for the .json and .md results")
    p.add_argument("--threads", type=int, default=None,
                   help="threads for numba/BLAS/Falconer (default: NUMBA_NUM_THREADS or 1)")
    a = p.parse_args()
    if a.reps is None:
        a.reps = (default_reps or {"toy": 2, "full": 5})[a.size]
    if a.threads is None:
        a.threads = int(os.environ.get("NUMBA_NUM_THREADS", "1"))
    return a


@dataclass
class Check:
    """One compared quantity. ``se`` is the standard error of ``measured - predicted``."""

    table: str
    name: str
    predicted: float
    measured: float
    se: float
    kind: str = "agree"            # agree | bias | info
    z_tol: float = 4.0
    direction: int = 0             # for kind="bias": expected sign of measured - predicted
    atol: float = 0.0
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def diff(self) -> float:
        return self.measured - self.predicted

    @property
    def z(self) -> float:
        if self.se is None or not np.isfinite(self.se) or self.se <= 0:
            return math.nan
        return self.diff / self.se

    @property
    def status(self) -> str:
        if self.kind == "info":
            return "info"
        if not (np.isfinite(self.measured) and np.isfinite(self.predicted)):
            return "FAIL" if self.kind == "agree" else "n/a"
        if self.kind == "agree":
            if abs(self.diff) <= self.atol:
                return "agrees"
            z = self.z
            return "agrees" if (np.isfinite(z) and abs(z) <= self.z_tol) else "DISAGREES"
        # bias
        if self.direction == 0:
            return "bias (reported)"
        z = self.z
        if np.isfinite(z) and np.sign(z) == self.direction and abs(z) >= self.z_tol:
            return "bias as expected"
        return "BIAS NOT SEEN"

    @property
    def failed(self) -> bool:
        return self.status in ("DISAGREES", "FAIL", "BIAS NOT SEEN")

    def row(self) -> dict:
        d = asdict(self)
        d.update(diff=self.diff, z=self.z, status=self.status)
        return d


def mean_se(values) -> tuple[float, float]:
    """Mean and its standard error (SD / sqrt(R), ddof 1) of replicate values; NaN-tolerant."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return math.nan, math.nan
    if v.size == 1:
        return float(v[0]), math.nan
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))


def paired(predicted, measured) -> tuple[float, float, float]:
    """Mean prediction, mean measurement, and the SE of their per-replicate difference."""
    p = np.asarray(predicted, dtype=float)
    m = np.asarray(measured, dtype=float)
    ok = np.isfinite(p) & np.isfinite(m)
    p, m = p[ok], m[ok]
    if p.size == 0:
        return math.nan, math.nan, math.nan
    se = float(np.std(m - p, ddof=1) / math.sqrt(p.size)) if p.size > 1 else math.nan
    return float(p.mean()), float(m.mean()), se


def fmt(x, digits=4) -> str:
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if not np.isfinite(x):
        return "-"
    return f"{x:.{digits}f}"


def markdown(checks: list[Check]) -> str:
    """Markdown tables grouped by ``Check.table``."""
    out = []
    tables: dict[str, list[Check]] = {}
    for c in checks:
        tables.setdefault(c.table, []).append(c)
    for title, rows in tables.items():
        out.append(f"\n#### {title}\n")
        out.append("| quantity | predicted | measured | diff | SE | z | verdict | note |")
        out.append("|---|---:|---:|---:|---:|---:|---|---|")
        for c in rows:
            out.append(f"| {c.name} | {fmt(c.predicted)} | {fmt(c.measured)} | {fmt(c.diff)} | "
                       f"{fmt(c.se)} | {fmt(c.z, 2)} | {c.status} | {c.note} |")
    return "\n".join(out) + "\n"


def finish(name: str, args, checks: list[Check], *, header: str = "", extra: dict | None = None,
           t0: float | None = None) -> None:
    """Print and save the results; exit 1 if any check failed."""
    elapsed = time.time() - t0 if t0 is not None else math.nan
    md = (f"### {name} (size={args.size}, reps={args.reps}, seed={args.seed}, "
          f"{elapsed:.0f} s)\n\n{header.strip()}\n" + markdown(checks))
    failed = [c for c in checks if c.failed]
    md += f"\n{len(checks)} checks, {len(failed)} failed.\n"
    print(md)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"{name}.md"), "w") as f:
            f.write(md)
        with open(os.path.join(args.out, f"{name}.json"), "w") as f:
            json.dump({"name": name, "size": args.size, "reps": args.reps, "seed": args.seed,
                       "elapsed_s": elapsed, "checks": [_json(c.row()) for c in checks],
                       "extra": _json(extra or {})}, f, indent=1)
    sys.exit(1 if failed else 0)


def _json(v):
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json(v.tolist())
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def set_threads(n: int) -> None:
    """Cap numba threads for this process (BLAS threads must be set in the environment)."""
    try:
        import numba

        numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))
    except Exception:  # pragma: no cover
        pass
