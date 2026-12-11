"""Cost of realistic founders (D-0134) against independent ones, and of drawing them on demand.

Two measurements (wall time here; peak memory from outside, with ``/usr/bin/time -v``):

* ``founders``: draw founders alone, ``--n`` founders on ``GenomeMap.human_like(--sites)``,
  ``--kind independent`` (``Independent``, U(0.05, 0.95)) or ``realistic``
  (`founders.realistic`), eagerly or with ``--lazy`` (then read ``--read-rows`` haplotypes over
  every site, in windows of the decoder's width, as a cohort decode would).
* ``cohort``: ``simulation:ukb_like@<version>`` with a cohort of ``--n-cohort`` on
  ``human_like(--sites)``, optionally with ``storage_options: {lazy_founders: true}``, then the
  cohort's dosages over chromosome ``--chrom``'s sites (summed, so nothing large is kept).

Aggregates only. Run: ``PYTHONPATH=src python validation/realistic_founders_cost.py founders
--kind realistic --n 800000 --sites 10000``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np


def cmd_founders(a):
    from popstatgensim.founders import Copying, Independent
    from popstatgensim.genome import GenomeMap

    try:
        from popstatgensim.founders import realistic
    except ImportError:                       # code before realistic founders: same cost
        def realistic(n):
            return Copying(base=Independent(n=n), panel_size=13, switches_per_morgan=417.0)

    m = GenomeMap.human_like(a.sites)
    spec = Independent(n=a.n) if a.kind == "independent" else realistic(a.n)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    if a.lazy:
        from popstatgensim.founders.lazy import lazy_founders

        f = lazy_founders(spec, m, rng)
    else:
        f = spec.generate(m, rng)
    t_draw = time.time() - t0
    t_read, s = 0.0, 0
    if a.lazy and a.read_rows:
        rows = np.sort(np.random.default_rng(1).choice(2 * a.n, a.read_rows, replace=False))
        w = int(getattr(f.haplotypes, "decode_width", 128))
        t0 = time.time()
        for lo in range(0, m.n_sites, w):
            s += int(f.haplotypes.block(lo, min(lo + w, m.n_sites), rows).sum())
        t_read = time.time() - t0
    out = dict(mode="founders", kind=a.kind, lazy=a.lazy, n=a.n, sites=a.sites,
               draw_s=round(t_draw, 2), read_rows=a.read_rows, read_s=round(t_read, 2),
               held_gb=round(f.haplotypes.nbytes / 1e9, 3))
    print(json.dumps(out), flush=True)


def cmd_cohort(a):
    from popstatgensim import profiles
    from popstatgensim.genome import GenomeMap

    sim = profiles.simulation(f"ukb_like@{a.version}")
    slots = {"genome": GenomeMap.human_like(a.sites)}
    if a.lazy:
        slots["storage_options"] = {"lazy_founders": True}
    t0 = time.time()
    sc = sim.cohort(a.n_cohort, seed=a.seed, **slots)
    t_build = time.time() - t0
    pop = sc.cohort.pop
    chrom = np.asarray(pop.map.chrom)
    sites = np.flatnonzero(chrom == a.chrom - 1)
    t0 = time.time()
    total = 0.0
    for s in range(0, sites.size, 4096):
        total += float(sc.cohort.view(sites[s:s + 4096]).dosages().sum())
    t_read = time.time() - t0
    out = dict(mode="cohort", version=a.version, lazy=a.lazy, n_cohort=a.n_cohort,
               members=int(len(sc.cohort.idx)), sites=a.sites, chrom=a.chrom,
               chrom_sites=int(sites.size), build_s=round(t_build, 1),
               dosage_read_s=round(t_read, 1),
               mean_dosage=round(total / max(1, sites.size * len(sc.cohort.idx)), 4))
    print(json.dumps(out), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("founders")
    f.add_argument("--kind", choices=["independent", "realistic"], required=True)
    f.add_argument("--n", type=int, default=800_000)
    f.add_argument("--sites", type=int, default=10_000)
    f.add_argument("--lazy", action="store_true")
    f.add_argument("--read-rows", type=int, default=0)
    f.add_argument("--seed", type=int, default=1)
    c = sp.add_parser("cohort")
    c.add_argument("--version", type=int, default=4)
    c.add_argument("--n-cohort", type=int, default=8000)
    c.add_argument("--sites", type=int, default=716_197)
    c.add_argument("--lazy", action="store_true")
    c.add_argument("--chrom", type=int, default=22)
    c.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    {"founders": cmd_founders, "cohort": cmd_cohort}[a.cmd](a)


if __name__ == "__main__":
    main()
