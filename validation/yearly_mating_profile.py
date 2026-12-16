"""Per-phase cost of the yearly mating model by population size, in two setups.

Runs a few generations of `YearlyMating` at a constant size per generation and records, per
generation, the process (CPU) time of each phase of the mating step and the process's peak
memory, plus the occupancy of the candidate grid's cells and the degrees of the candidate graph.

Setups:

``uk``       the UK population of validation/mating_fit_uk (``population:uk_1900_1970@5``'s
             geography, ages and places on the 1975 density map of Great Britain) with the
             provisional fitted yearly model (``uk_yearly_provisional``, arm A: age and location
             kernels, the location kernel 7 km wide), without its per-generation overrides
             (the size here is constant);
``generic``  validation/yearly_mating_scale.py's setup: a 20 x 20 grid of demes, age and
             location kernels and a relatedness penalty.

Phases (CPU seconds, ``time.process_time``):

``ancestors``   the ancestor table of the relatedness penalty (``ancestor_table``);
``grid``        the grid columns and cells of each year's pool;
``propose``     the candidate proposals of both sexes (``_grid_candidates``);
``scale``       the per-year scale of the pair term (``log_pair_term_scale``);
``graph``       the symmetric candidate graph and its deduplication (``_build_graph``,
                ``_edge_rows``);
``weights``     the edge weights ``w / (n pi)``, kinship included (``_edge_weights``);
                ``--split_kinship`` also times them without kinship (``weights_nokin``);
``sweeps``      the heat-bath sweeps (``_hb_graph``, and ``_hb_exact`` for small pools);
``reproduce``   the reproduction kernel, size solve included (``_reproduce``);
``match_other`` the rest of the matching phase (the yearly loop in Python);
``rest``        the rest of the mating step (``YearlyMating.pair`` outside ``simulate``,
                ancestors excluded).

    OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/yearly_mating_profile.py \
        --setup uk --n 20000 --generations 3 --out OUT
    python validation/yearly_mating_profile.py summarize OUT [OUT2 ...]     # tables and slopes

Aggregates only.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PH = defaultdict(float)          # phase -> CPU seconds in the current generation
OCC: dict = {}                   # occupancy accumulators of the current generation


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def rss_gb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def _timed(phase, fn):
    def wrap(*a, **k):
        t = time.process_time()
        try:
            return fn(*a, **k)
        finally:
            PH[phase] += time.process_time() - t
    wrap.__wrapped__ = fn
    return wrap


def _occupancy(cell_from, cell_to, pool, K):
    """Accumulate the cell occupancy of ``cell_to`` seen by the members of ``cell_from``."""
    if cell_to.shape[1] == 0 or cell_to.shape[0] == 0:
        return
    _, inv, cnt = np.unique(cell_to, axis=0, return_inverse=True, return_counts=True)
    occ_ind = cnt[inv.ravel()]                     # occupancy of each member's own cell
    OCC.setdefault("occ_ind", []).append(occ_ind.astype(np.int32))
    OCC.setdefault("cells", []).append(cnt.astype(np.int32))
    OCC.setdefault("pool", []).append(np.asarray(pool, np.int64).astype(np.int32))


def instrument(split_kinship: bool):
    from popstatgensim.mating.yearly import _kernels as K
    from popstatgensim.mating.yearly import matching as M
    from popstatgensim.mating.yearly import model as YM

    orig_gc = K._grid_candidates

    def grid_candidates(cell_from, cell_to, ncell, Kc, eps, seed):
        t = time.process_time()
        out = orig_gc(cell_from, cell_to, ncell, Kc, eps, seed)
        PH["propose"] += time.process_time() - t
        _occupancy(cell_from, cell_to, out[2], Kc)
        return out

    K._grid_candidates = grid_candidates
    orig_bg = K._build_graph

    def build_graph(cand_f, cand_m, nm):
        t = time.process_time()
        out = orig_bg(cand_f, cand_m, nm)
        PH["graph"] += time.process_time() - t
        ptr_f, _, ptr_m = out[0], out[1], out[2]
        df, dm = np.diff(ptr_f), np.diff(ptr_m)
        OCC.setdefault("deg_max", []).append(int(max(df.max(initial=0), dm.max(initial=0))))
        OCC.setdefault("edges", []).append(int(ptr_f[-1]))
        OCC.setdefault("nodes", []).append(int(df.size + dm.size))
        return out

    K._build_graph = build_graph
    K._edge_rows = _timed("graph", K._edge_rows)
    orig_ew = K._edge_weights

    def edge_weights(*a):
        t = time.process_time()
        out = orig_ew(*a)
        PH["weights"] += time.process_time() - t
        if split_kinship and a[6]:
            b = list(a)
            b[6] = False
            t = time.process_time()
            orig_ew(*b)
            PH["weights_nokin"] += time.process_time() - t
        return out

    K._edge_weights = edge_weights
    K._hb_graph = _timed("sweeps", K._hb_graph)
    K._hb_exact = _timed("sweeps", K._hb_exact)
    K._reproduce = _timed("reproduce", K._reproduce)
    M.grid_columns = _timed("grid", M.grid_columns)
    M._cells = _timed("grid", M._cells)
    M.log_pair_term_scale = _timed("scale", M.log_pair_term_scale)
    YM.sample_matching = _timed("sample_matching", YM.sample_matching)
    YM.ancestor_table = _timed("ancestors", YM.ancestor_table)
    YM.YearlyMating.simulate = _timed("simulate", YM.YearlyMating.simulate)
    YM.YearlyMating.pair = _timed("pair", YM.YearlyMating.pair)


def phases() -> dict:
    p = dict(PH)
    inner = sum(p.get(k, 0.0) for k in ("grid", "propose", "scale", "graph", "weights",
                                       "weights_nokin", "sweeps"))
    out = {k: p.get(k, 0.0) for k in ("ancestors", "grid", "propose", "scale", "graph", "weights",
                                      "sweeps", "reproduce")}
    if "weights_nokin" in p:
        out["weights_nokin"] = p["weights_nokin"]
    sm = p.get("sample_matching", 0.0)
    out["sample_matching_other"] = sm - inner
    out["match_other"] = p.get("simulate", 0.0) - sm - p.get("reproduce", 0.0)
    out["rest"] = p.get("pair", 0.0) - p.get("simulate", 0.0) - p.get("ancestors", 0.0)
    out["mating_total"] = p.get("pair", 0.0) - p.get("weights_nokin", 0.0)
    return out


def occupancy(K: int) -> dict:
    if "occ_ind" not in OCC:
        return {}
    occ = np.concatenate(OCC["occ_ind"]).astype(np.float64)
    cells = np.concatenate(OCC["cells"]).astype(np.float64)
    pool = np.concatenate(OCC["pool"]).astype(np.float64)
    return {"cell_occupancy_mean_by_cell": float(cells.mean()),
            "cell_occupancy_mean_by_individual": float(occ.mean()),
            "cell_occupancy_p99_by_individual": float(np.quantile(occ, 0.99)),
            "cell_occupancy_max": float(cells.max()),
            "share_in_cells_above_K": float((occ > K).mean()),
            "pool_mean": float(pool.mean()), "pool_p99": float(np.quantile(pool, 0.99)),
            "pool_max": float(pool.max()),
            "graph_degree_max": int(max(OCC["deg_max"])),
            "edges_per_node": float(sum(OCC["edges"]) / max(1, sum(OCC["nodes"]))),
            "pools": len(OCC["cells"]) // 2}


def uk_trajectory(scale: float):
    """``(founders, SizeTrajectory)`` of validation/mating_fit_uk's reduced UK run at ``scale``
    (its ``costs`` stage: the last 8 generations of the reference trajectory)."""
    import yaml
    from popstatgensim.population.size import SizeTrajectory

    sys.path.insert(0, os.path.join(HERE, "mating_fit_uk"))
    import run as R

    with open(os.path.join(HERE, "mating_fit_uk", "config.yaml")) as f:
        C = yaml.safe_load(f)
    n0, sizes, _ = R.uk_sizes(C, scale)
    return n0, SizeTrajectory(sizes={g: int(s) for g, s in sizes.items()})


def uk_population(n: int, seed: int, generations: int, k: int | None, overrides: bool = False,
                  trajectory=None):
    from popstatgensim import profiles
    from popstatgensim.population.size import SizeTrajectory
    from popstatgensim.profiles import mating_fit as MF
    from popstatgensim.simulation.population import Population

    model = MF.fitted_model("uk_yearly_provisional", arm="A", with_overrides=overrides)
    if k is not None:
        model = model.replace(candidates=model.candidates.replace(k=k))
    P5 = profiles.population("population:uk_1900_1970@5")
    if trajectory is None:
        ts = SizeTrajectory(sizes={str(g): int(n) for g in range(1, generations + 1)})
    else:
        n, ts = trajectory
    ps = P5.spec(int(n), int(seed), skip="pedigree_only")
    ps = ps.replace(mating=model, target_sizes=ts, birth_years=None, schedule=())
    return Population.from_spec(ps), model


def generic_population(n: int, seed: int, k: int | None):
    import popstatgensim as psg
    from popstatgensim.founders.structured import grid_levels
    from yearly_mating_scale import model as scale_model

    G = 20
    per = n // (G * G)
    S = psg.Structure.grid(G, G, n=per, m=0.2)
    L = grid_levels(G, G)
    founders = psg.founders.Structured.grid(G, G, n=per, fst_by_level=(0.01 / max(L, 1),) * L)
    m = scale_model(2.5, 1.0, 20.0, 32 if k is None else k)
    pop = psg.Population(genome=psg.GenomeMap.uniform(2000, n_chrom=2, morgans=2.0),
                         founders=founders, structure=S, mating=m, seed=seed,
                         storage_options={"crossover_draw": "stream"})
    return pop, m


PHASES = ("ancestors", "grid", "propose", "scale", "graph", "weights", "sweeps", "reproduce",
          "sample_matching_other", "match_other", "rest", "mating_total")


def summarize(dirs, skip_first: int = 1) -> dict:
    """Per setup and size: mean CPU seconds per phase over the generations after the first
    ``skip_first`` (the first holds the founders' generation and loading compiled kernels), peak
    memory, and the log-log slope of each phase against size between consecutive sizes and over
    all sizes (least squares)."""
    import glob

    runs = defaultdict(dict)
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "profile_*.json"))):
            r = json.load(open(f))
            if r["args"].get("trajectory") is not None or r["args"].get("tag"):
                continue
            rows = r["rows"][skip_first:] or r["rows"]
            ph = {k: float(np.mean([x["phases"].get(k, 0.0) for x in rows])) for k in PHASES}
            if any("weights_nokin" in x["phases"] for x in rows):
                ph["kinship"] = float(np.mean([x["phases"]["weights"] - x["phases"]["weights_nokin"]
                                               for x in rows]))
            occ = rows[-1]["occupancy"]
            runs[r["info"]["setup"]][int(r["info"]["n"])] = {
                "phases": ph, "peak_gb": r["peak_gb"], "occupancy": occ,
                "adults": float(np.mean([x["adults"] for x in rows]))}
    out = {}
    for setup, by_n in runs.items():
        ns = sorted(by_n)
        slopes = {}
        for k in list(by_n[ns[0]]["phases"]):
            y = np.array([max(by_n[n]["phases"][k], 1e-9) for n in ns])
            x = np.array([by_n[n]["adults"] for n in ns])
            if len(ns) >= 2 and np.all(y > 1e-6):
                slopes[k] = {"overall": float(np.polyfit(np.log(x), np.log(y), 1)[0]),
                             "consecutive": [float(np.log(y[i + 1] / y[i]) / np.log(x[i + 1] / x[i]))
                                             for i in range(len(ns) - 1)]}
        out[setup] = {"sizes": {str(n): by_n[n] for n in ns}, "slopes": slopes}
    return out


def print_summary(S: dict) -> None:
    for setup, d in S.items():
        ns = list(d["sizes"])
        print(f"\n== {setup}: CPU s per generation (mean of generations after the first)")
        print("phase".ljust(22) + "".join(n.rjust(10) for n in ns) + "   slope")
        keys = list(d["sizes"][ns[0]]["phases"])
        for k in keys:
            vals = "".join(f"{d['sizes'][n]['phases'][k]:10.2f}" for n in ns)
            sl = d["slopes"].get(k, {}).get("overall")
            print(k.ljust(22) + vals + (f"   {sl:5.2f}" if sl is not None else ""))
        print("peak_gb".ljust(22) + "".join(f"{d['sizes'][n]['peak_gb']:10.2f}" for n in ns))
        for q in ("cell_occupancy_mean_by_individual", "cell_occupancy_p99_by_individual",
                  "cell_occupancy_max", "share_in_cells_above_K", "pool_mean", "pool_max",
                  "graph_degree_max", "edges_per_node"):
            print(q[:22].ljust(22) + "".join(f"{d['sizes'][n]['occupancy'].get(q, float('nan')):10.2f}"
                                             for n in ns))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        S = summarize(sys.argv[2:])
        print_summary(S)
        print("JSON " + json.dumps(S))
        return
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", choices=("uk", "generic"), default="uk")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--split_kinship", action="store_true")
    p.add_argument("--overrides", action="store_true",
                   help="uk: keep the fitted model's per-generation overrides (propensities of "
                        "the tail generations), at the same constant size")
    p.add_argument("--trajectory", type=float, default=None, metavar="SCALE",
                   help="uk: the sizes of mating_fit_uk's costs stage at this scale (founders and "
                        "8 generations; --n is then ignored)")
    p.add_argument("--max_gb", type=float, default=2.5,
                   help="stop after a generation whose resident memory exceeds this")
    p.add_argument("--out", default=None)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    instrument(a.split_kinship)
    t0 = time.process_time()
    if a.setup == "uk":
        traj = None if a.trajectory is None else uk_trajectory(a.trajectory)
        pop, m = uk_population(a.n, a.seed, a.generations, a.k, a.overrides, traj)
    else:
        pop, m = generic_population(a.n, a.seed, a.k)
    K = m.candidates.k
    info = {"setup": a.setup, "n": a.n, "k": K, "affinity": str(m.affinity),
            "relatedness_penalty": m.relatedness_penalty,
            "construction_cpu_s": time.process_time() - t0, "peak_gb": peak_gb()}
    print("INFO " + json.dumps(info), flush=True)
    rows = []
    for g in range(1, a.generations + 1):
        PH.clear()
        OCC.clear()
        c0, w0 = time.process_time(), time.perf_counter()
        pop.run(1)
        row = {"generation": g, "adults": int(pop.individuals.generation_sizes[g - 1]),
               "born": int(pop.individuals.generation_sizes[g]),
               "generation_cpu_s": time.process_time() - c0,
               "generation_wall_s": time.perf_counter() - w0,
               "mating_wall_s": pop.log[g]["timing"]["mating"],
               "years": pop.log[g]["mating"]["yearly"]["years"],
               "samplers": pop.log[g]["mating"]["yearly"]["samplers"],
               "solve_iterations": pop.log[g]["mating"]["yearly"]["solve_iterations"],
               "pair_years": pop.log[g]["mating"]["yearly"]["pair_years"],
               "phases": phases(), "occupancy": occupancy(K), "rss_gb": rss_gb(),
               "peak_gb": peak_gb()}
        rows.append(row)
        print("ROW " + json.dumps(row), flush=True)
        if row["rss_gb"] > a.max_gb:
            print(f"stopping: resident {row['rss_gb']:.2f} GB above {a.max_gb}", flush=True)
            break
    out = {"info": info, "args": vars(a), "rows": rows, "peak_gb": peak_gb()}
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        name = f"profile_{a.setup}_{a.n}{('_' + a.tag) if a.tag else ''}.json"
        with open(os.path.join(a.out, name), "w") as f:
            json.dump(out, f, indent=1)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
