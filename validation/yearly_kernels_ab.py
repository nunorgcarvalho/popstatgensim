"""A/B timing of the yearly mating kernels: this tree against another source tree, interleaved.

Captures one generation's candidate pools (and its reproduction phase) from a run of the
profiling setup (validation/yearly_mating_profile.py), then times each kernel of both trees on
the same inputs in alternation, ``--reps`` times, in process time, and checks that the outputs
are identical. Interleaving in one process keeps a shared, busy node from biasing the
comparison the way separate runs at different times do.

    PYTHONPATH=src python validation/yearly_kernels_ab.py --other OTHER_SRC --setup uk --n 74000

Aggregates only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_other(src):
    path = os.path.join(src, "popstatgensim", "mating", "yearly", "_kernels.py")
    spec = importlib.util.spec_from_file_location("_kernels_other", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--other", required=True, help="src directory of the tree to compare with")
    p.add_argument("--setup", choices=("uk", "generic"), default="uk")
    p.add_argument("--n", type=int, default=74000)
    p.add_argument("--generations", type=int, default=2, help="the last one is captured")
    p.add_argument("--pools", type=int, default=12, help="pools captured (the largest)")
    p.add_argument("--reps", type=int, default=5)
    a = p.parse_args()
    import yearly_mating_profile as H
    from popstatgensim.mating.yearly import _kernels as K

    O = load_other(a.other)
    if a.setup == "uk":
        pop, _ = H.uk_population(a.n, 1, a.generations, None)
    else:
        pop, _ = H.generic_population(a.n, 1, None)
    pop.run(a.generations - 1)
    cap = {"gc": [], "ew": [], "rep": []}
    real = {k: getattr(K, k) for k in ("_grid_candidates", "_edge_weights", "_reproduce")}

    def gc(*args):
        out = real["_grid_candidates"](*args)
        cap["gc"].append((args[0].shape[0], args))
        return out

    def ew(*args):
        cap["ew"].append((args[0].shape[0], args))
        return real["_edge_weights"](*args)

    def rep(*args):
        cap["rep"].append(args)
        return real["_reproduce"](*args)

    K._grid_candidates, K._edge_weights, K._reproduce = gc, ew, rep
    pop.run(1)
    for k, f in real.items():
        setattr(K, k, f)
    # proposals come in pairs (females, then males of the same pool): keep the largest pools
    calls = cap["gc"]
    by_pool = sorted(range(len(calls) // 2), key=lambda q: -(calls[2 * q][0] + calls[2 * q + 1][0]))
    gcs = [calls[2 * q + s] for q in sorted(by_pool[: a.pools]) for s in (0, 1)]
    ews = sorted(cap["ew"], key=lambda r: -r[0])[: a.pools]
    solve = [r for r in cap["rep"] if not r[-1]]
    final = [r for r in cap["rep"] if r[-1]][-1]

    def graph_inputs():
        # the graphs of the captured pools: rebuild them from captured candidates
        out = []
        for _, args in gcs:
            out.append(real["_grid_candidates"](*args)[0])
        return out

    cands = graph_inputs()
    pairs = [(cands[i], cands[i + 1]) for i in range(0, len(cands) - 1, 2)]
    for cf, cm in pairs:              # each pool's female and male proposals index each other
        assert cf.max(initial=-1) < cm.shape[0] and cm.max(initial=-1) < cf.shape[0]

    def t_gc(mod):
        return [mod._grid_candidates(*args) for _, args in gcs]

    def t_graph(mod):
        return [mod._build_graph(cf, cm, cm.shape[0]) for cf, cm in pairs]

    def t_ew(mod):
        return [mod._edge_weights(*args) for _, args in ews]

    def t_solve_new(mod):
        return [mod._reproduce(*r) for r in solve]

    def t_solve_old(mod):
        return [mod._reproduce(*r[:-1]) for r in solve]

    def same(x, y):
        if isinstance(x, (list, tuple)):
            return len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
        if isinstance(x, np.ndarray):
            return x.shape == y.shape and np.array_equal(x, y)
        return x == y

    tests = {"propose": (t_gc, t_gc), "graph": (t_graph, t_graph), "weights": (t_ew, t_ew),
             "solve": (t_solve_new, t_solve_old)}
    res = {}
    for name, (fn_new, fn_old) in tests.items():
        a_new, a_old = fn_new(K), fn_old(O)          # compile and check
        if name == "solve":
            ident = all(x[2] == y[2] and x[3] == y[3] for x, y in zip(a_new, a_old))
        else:
            ident = same(a_new, a_old)
        tn, to = [], []
        for _ in range(a.reps):
            c = time.process_time(); fn_old(O); to.append(time.process_time() - c)
            c = time.process_time(); fn_new(K); tn.append(time.process_time() - c)
        res[name] = {"old_s": float(np.median(to)), "new_s": float(np.median(tn)),
                     "ratio": float(np.median(tn) / np.median(to)), "identical": bool(ident)}
        print(name, json.dumps(res[name]), flush=True)
    info = {"setup": a.setup, "n": a.n, "pools": len(ews), "solve_calls": len(solve),
            "pair_years": int(final[0].shape[0])}
    print("AB " + json.dumps({"info": info, "results": res}), flush=True)


if __name__ == "__main__":
    main()
