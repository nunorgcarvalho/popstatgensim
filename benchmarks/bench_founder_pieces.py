"""Benchmark founder alleles drawn on demand (``founders._pcg``) against the full draw.

For an `Independent` founder spec, times:

- ``full``: ``spec.generate`` (every allele of every founder haplotype, packed);
- ``layout``: the layout pass (`founder_stream`: frequencies, thresholds, one jump per stream
  block; no allele drawn);
- ``dense``: ``R`` random haplotypes in every stream block (`FounderStream.pieces`), the
  cohort's founder material if each cohort haplotype descended from one founder;
- ``scattered``: ``R * B`` single (haplotype, stream block) pieces, ``R`` random haplotypes per
  block, sorted by block (`FounderStream.scattered`), the access pattern of decoding mosaics;
- ``numpy_jump``: per piece, numpy's own ``advance`` from Python (set the block's state,
  advance, draw), on a sample of pieces, for scale;
- ``raw``: draws per second of the compiled generator and of numpy's ``random_raw``.

Every on-demand piece is checked bit for bit against the full draw. Prints one JSON line per
stage (wall seconds, peak and current RSS in MB) and a summary line.

Example (UK Biobank-like founders: 1,000,000 haplotypes, 10,000 sites)::

    python benchmarks/bench_founder_pieces.py --n 500000 --sites 10000 --cohort-haps 40000
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=500_000, help="founders (2n haplotypes)")
    p.add_argument("--sites", type=int, default=10_000, help="number of sites M")
    p.add_argument("--cohort-haps", type=int, nargs="+", default=[40_000],
                   help="haplotypes R drawn per stream block (one run per value)")
    p.add_argument("--numpy-sample", type=int, default=20_000,
                   help="pieces timed with numpy's advance (extrapolated)")
    p.add_argument("--threads", type=int, default=1, help="numba threads")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def _rss_mb() -> tuple[float, float]:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # KB on Linux
    try:
        with open("/proc/self/statm") as fh:
            cur = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:                                                          # pragma: no cover
        cur = float("nan")
    return round(peak, 1), round(cur, 1)


def _report(stage: str, seconds: float, **extra) -> None:
    peak, cur = _rss_mb()
    print(json.dumps({"stage": stage, "seconds": round(seconds, 3), "peak_rss_mb": peak,
                      "rss_mb": cur, **extra}), flush=True)


def main() -> None:
    args = _parse()
    import numba
    import numpy as np

    from popstatgensim.founders import Independent, _pcg
    from popstatgensim.genome import GenomeMap

    numba.set_num_threads(args.threads)
    spec = Independent(n=args.n)
    genome = GenomeMap.unlinked_sites(args.sites)

    t = time.perf_counter()                          # compile everything on a tiny problem
    tiny = Independent(n=50)
    st = _pcg.founder_stream(tiny, 100, np.random.default_rng(0))
    tiny.generate(GenomeMap.unlinked_sites(100), np.random.default_rng(0))
    st.pieces(np.arange(4), np.arange(st.starts.shape[0]))
    st.scattered(np.arange(4), np.zeros(4, dtype=np.int64))
    _report("compile", time.perf_counter() - t)

    n_raw = 50_000_000                               # raw generator throughput
    bg = np.random.PCG64(args.seed)
    s, _ = _pcg.state_of(bg)
    t = time.perf_counter()
    bg.random_raw(n_raw)
    t_np_raw = time.perf_counter() - t
    t = time.perf_counter()
    _pcg.random_raw(s, n_raw)
    t_nb_raw = time.perf_counter() - t
    _report("raw", t_nb_raw, draws=n_raw, numba_ns_per_draw=round(1e9 * t_nb_raw / n_raw, 3),
            numpy_ns_per_draw=round(1e9 * t_np_raw / n_raw, 3))

    t = time.perf_counter()
    f = spec.generate(genome, np.random.default_rng(args.seed), packed=True)
    t_full = time.perf_counter() - t
    _report("full", t_full, haplotypes=2 * args.n, sites=args.sites)

    t = time.perf_counter()
    st = _pcg.founder_stream(spec, args.sites, np.random.default_rng(args.seed))
    t_layout = time.perf_counter() - t
    nb = int(st.starts.shape[0])
    _report("layout", t_layout, stream_blocks=nb, block_width=int(st.widths[0]))

    k = st.n_haplotypes
    bits = f.haplotypes._bits
    nbytes = bits.shape[1]
    rng = np.random.default_rng(args.seed + 1)
    summary = {"haplotypes": k, "sites": args.sites, "threads": args.threads,
               "full_s": round(t_full, 3), "layout_s": round(t_layout, 3)}

    for r in args.cohort_haps:
        rows = np.sort(rng.choice(k, r, replace=False))
        t = time.perf_counter()
        got = st.pieces(rows, np.arange(nb))
        t_dense = time.perf_counter() - t
        ok = True
        for c in range(0, r, 4096):
            ref = f.haplotypes.block(0, args.sites, rows[c:c + 4096])
            ok &= np.array_equal(got[c:c + 4096], ref)
        del got
        _report("dense", t_dense, cohort_haps=r, pieces=r * nb, identical=bool(ok))

        blocks = np.repeat(np.arange(nb), r)
        prow = rng.integers(0, k, r * nb)
        t = time.perf_counter()
        got = st.scattered(prow, blocks)
        t_scat = time.perf_counter() - t
        pw = st.widths[blocks]
        wmax = got.shape[1]
        nby = (wmax + 7) // 8
        ok_s = True
        for c in range(0, prow.shape[0], 1 << 20):
            sl = slice(c, c + (1 << 20))
            cols = np.minimum(st.starts[blocks[sl]][:, None] // 8 + np.arange(nby), nbytes - 1)
            want = np.unpackbits(bits[prow[sl][:, None], cols], axis=1)[:, :wmax]
            want[np.arange(wmax) >= pw[sl][:, None]] = 0
            ok_s &= np.array_equal(got[sl], want)
        del got
        _report("scattered", t_scat, cohort_haps=r, pieces=int(prow.shape[0]),
                identical=bool(ok_s))
        summary[f"dense_{r}_s"] = round(t_dense, 3)
        summary[f"scattered_{r}_s"] = round(t_scat, 3)
        summary[f"identical_{r}"] = bool(ok and ok_s)

    # numpy's own jump, one Python-level advance per piece, for scale
    ns = args.numpy_sample
    bg = np.random.PCG64()
    rows = rng.integers(0, k, ns)
    blocks = rng.integers(0, nb, ns)
    w = int(st.widths[0])
    t = time.perf_counter()
    for r, i in zip(rows.tolist(), blocks.tolist()):
        _pcg.set_state(bg, st.states[i])
        bg.advance(r * w // 2)
        bg.random_raw(w // 2)
    t_np = time.perf_counter() - t
    _report("numpy_jump", t_np, pieces=ns, us_per_piece=round(1e6 * t_np / ns, 3))
    summary["numpy_jump_us_per_piece"] = round(1e6 * t_np / ns, 3)
    print(json.dumps({"summary": summary}), flush=True)


if __name__ == "__main__":
    main()
